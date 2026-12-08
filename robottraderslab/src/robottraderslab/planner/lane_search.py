from collections.abc import Mapping, Sequence
from functools import partial
from itertools import chain

from robottraderslab_core import Symbol
from robottraderslab_core.engine import StepCount, to_step_count
from robottraderslab_core.exchanges import OrderSide
from robottraderslab_core.futures import (
    BatchableOrderAction,
    ClosePositionAction,
    FuturesMarketOrderAction,
)

from .lane_order import LaneKind, LaneOrder, Step, symbols_of
from .ledger import Count, Ledger
from .resting import exit_steps_resting, exits_carried, is_limit, orders_carried

SEARCH_LIMIT = 9
STATE_BUDGET = 2000

type Move = tuple[int, int, StepCount, bool]
type _Rested = tuple[StepCount, StepCount, StepCount, StepCount]
type _State = tuple[
    frozenset[int], tuple[StepCount, ...], tuple[Count, ...], tuple[_Rested, ...]
]
type _Value = tuple[int, float, int, float, int, float]
type _Lane = tuple[
    Sequence[LaneOrder],
    tuple[tuple[int, ...], ...],
    dict[Symbol, int],
    tuple[int, ...],
    frozenset[int],
    frozenset[int],
    dict[_State, _Value],
    tuple[tuple[int, ...], ...],
    dict[tuple[Symbol, OrderSide], StepCount],
    dict[tuple[Symbol, OrderSide], StepCount],
]

_RO_CAPPED = 0
_RO_UNCAPPED = 1
_RO_NO_EXIT = 2
_RESTING = 3
_GIVING_ENTRY = 4
_AWAITED_ENTRY = 5
_PLAIN = 6
_ENTRY = 7
_CUT = 8
_PIECES = (_RO_CAPPED, _RO_UNCAPPED, _RO_NO_EXIT)
_MARKET = (LaneKind.EXIT, LaneKind.ENTRY)
_MOVED = (LaneKind.EXIT, LaneKind.ENTRY, LaneKind.RESTING)
_NONE_RESTED: _Rested = (0, 0, 0, 0)
_SIDES = (OrderSide.SELL, OrderSide.BUY)
_TRIGGER_SLOT = 2


def best_move(
    orders: Sequence[LaneOrder],
    ledgers: Mapping[Symbol, Ledger],
    account_orders: Sequence[LaneOrder],
) -> Move | None:
    """Return the lane's next market order, resting exit or cut: the first move of the completion that delivers the most exit steps.

    Every completion of the lane's market orders and resting exits that
    keeps each order's waits is weighed first by the exit steps it sends at
    market in the worst of each entry's answers (nothing, half, whole) and,
    among those tied, in their mean, each answer known before the next
    move; then by the steps its resting exits still hold once every order
    is sent, worst then mean; then by the fewest steps resting beyond what
    the position holds then. A reduce-only piece is what the position
    closes on its symbol's count, a plain part goes only once the position
    closes nothing on its side and its count is exact or may be read exact,
    a piece of an order the strategy did not book as an exit leaves the
    room of every exit of its side still to send and delivers nothing, and
    an exit with neither piece nor plain part is cut only when no
    completion delivers it. A resting exit is a move once its waits are met
    and rests what the position closes on its side at its turn, a limit
    less the reduce-only limits resting on that side. Ties go to a capped
    exit's piece, then an uncapped one's, a piece of an order booked as no
    exit, a resting exit, an entry giving an exit room, an entry an exit
    waits on, a plain part, any other entry and a cut; then to the tag, the
    side and the size, an entry or a piece an order waits on and any other
    exit no order waits on first.
    The pending orders are searched in groups, two orders sharing one when
    they share a symbol, when one waits on the other or when they are
    members of one booked batch, chained, and the first in the tie order
    among the groups' best moves is returned. Beyond `SEARCH_LIMIT` market
    orders pending in a group or `STATE_BUDGET` states weighed for it, the
    group's move is the first in the tie order, a resting exit behind every
    market order that may go so that it rests against the position they
    leave, save an entry or a plain part that would take the room the
    capped exits of its side still need for good, which goes behind the
    other side's first plain part or, for an entry, its first entry.

    Returns:
        The order's place in `orders`, its rank, the steps it sends or rests
        and whether they go reduce-only; None when no order of the lane may
        be sent or cut.
    """
    lane, start = _lane_of(orders, ledgers, account_orders)
    state = _settled(lane, start)
    chosen = [
        move
        for group in _groups(lane, state)
        if (move := _group_move(_searched_apart(lane, group), state)) is not None
    ]
    return min(chosen, key=partial(_tie, lane), default=None)


def is_cut(move: Move) -> bool:
    """Whether the move cuts its exit, sending nothing of it."""
    return move[1] == _CUT


def as_step(move: Move, orders: Sequence[LaneOrder]) -> Step:
    """Return the step a move sends: its order, the steps and the reduce-only flag."""
    at, _, steps, reduce_only = move
    return (orders[at], steps, reduce_only)


def _lane_of(
    orders: Sequence[LaneOrder],
    ledgers: Mapping[Symbol, Ledger],
    account_orders: Sequence[LaneOrder],
) -> tuple[_Lane, _State]:
    carried = chain.from_iterable(map(symbols_of, orders))
    symbols = sorted({symbol for symbol in carried if symbol in ledgers}, key=str)
    place = {id(order): at for at, order in enumerate(orders)}
    waits = tuple(_places(order.waits_on, place) for order in orders)
    exits = [
        at
        for at, order in enumerate(orders)
        if order.kind is LaneKind.EXIT and not order.done
    ]
    pending = tuple(
        at for at, order in enumerate(orders) if not order.done and order.kind in _MOVED
    )
    lane: _Lane = (
        orders,
        waits,
        {symbol: at for at, symbol in enumerate(symbols)},
        pending,
        frozenset(chain.from_iterable(waits)),
        _reached(waits, exits),
        {},
        tuple(_behind(order, orders, place) for order in orders),
        _held_outside(ledgers, symbols, _outside(orders, account_orders)),
        _covered(ledgers, symbols),
    )
    return lane, _start(orders, ledgers, symbols)


def _start(
    orders: Sequence[LaneOrder],
    ledgers: Mapping[Symbol, Ledger],
    symbols: Sequence[Symbol],
) -> _State:
    return (
        frozenset(at for at, order in enumerate(orders) if order.done),
        tuple(order.residual for order in orders),
        tuple(ledgers[symbol].count() for symbol in symbols),
        tuple(_NONE_RESTED for _ in symbols),
    )


def _outside(
    orders: Sequence[LaneOrder], account_orders: Sequence[LaneOrder]
) -> list[LaneOrder]:
    inside = {id(order) for order in orders}
    return [
        order for order in account_orders if id(order) not in inside and not order.done
    ]


def _held_outside(
    ledgers: Mapping[Symbol, Ledger],
    symbols: Sequence[Symbol],
    outside: Sequence[LaneOrder],
) -> dict[tuple[Symbol, OrderSide], StepCount]:
    held: dict[tuple[Symbol, OrderSide], StepCount] = {}
    for symbol in symbols:
        for side in (OrderSide.BUY, OrderSide.SELL):
            held[(symbol, side)] = ledgers[symbol].held_resting(side) + sum(
                _held_by(order, symbol, side) for order in outside
            )
    return held


def _covered(
    ledgers: Mapping[Symbol, Ledger], symbols: Sequence[Symbol]
) -> dict[tuple[Symbol, OrderSide], StepCount]:
    covered: dict[tuple[Symbol, OrderSide], StepCount] = {}
    for symbol in symbols:
        for side in _SIDES:
            covered[(symbol, side)] = ledgers[symbol].covered(side)
    return covered


def _held_by(order: LaneOrder, symbol: Symbol, side: OrderSide) -> StepCount:
    if order.kind is LaneKind.RESTING:
        return exit_steps_resting(order.booked, symbol, side)
    if order.kind is not LaneKind.EXIT or not order.booked.is_exit:
        return 0
    return order.residual if order.symbol == symbol and order.side is side else 0


def _behind(
    order: LaneOrder, orders: Sequence[LaneOrder], place: Mapping[int, int]
) -> tuple[int, ...]:
    if order.kind is not LaneKind.RESTING or not order.rides or order.batch is None:
        return ()
    mates = [
        other
        for other in orders
        if other.batch is order.batch and other.kind is not LaneKind.RESTING
    ]
    return _places(mates, place)


def _places(awaited: Sequence[LaneOrder], place: Mapping[int, int]) -> tuple[int, ...]:
    return tuple(place[id(order)] for order in awaited if id(order) in place)


def _reached(waits: Sequence[tuple[int, ...]], starts: Sequence[int]) -> frozenset[int]:
    reached: set[int] = set()
    stack = list(chain.from_iterable(waits[at] for at in starts))
    while stack:
        at = stack.pop()
        if at not in reached:
            reached.add(at)
            stack.extend(waits[at])
    return frozenset(reached)


def _settled(lane: _Lane, state: _State) -> _State:
    orders, waits = lane[0], lane[1]
    done, residuals, counts, rested = state
    changed = True
    while changed:
        changed = False
        for at, order in enumerate(orders):
            if at in done or order.kind in _MOVED:
                continue
            if not all(awaited in done for awaited in waits[at]):
                continue
            if order.kind is LaneKind.CLOSE and order.symbol in lane[2]:
                counts = _closed(lane, counts, order)
            done = done | {at}
            changed = True
    return (done, residuals, counts, rested)


def _groups(lane: _Lane, state: _State) -> list[tuple[int, ...]]:
    done = state[0]
    root: dict[int, int] = {}
    first: dict[object, int] = {}
    for at in range(len(lane[0])):
        if at in done:
            continue
        root[at] = at
        for link in _links(lane, at, done):
            if link in first:
                root[_root_of(root, at)] = _root_of(root, first[link])
            else:
                first[link] = at
    grouped: dict[int, list[int]] = {}
    for at in lane[3]:
        if at not in done:
            grouped.setdefault(_root_of(root, at), []).append(at)
    return [tuple(group) for group in grouped.values()]


def _links(lane: _Lane, at: int, done: frozenset[int]) -> list[object]:
    order = lane[0][at]
    links: list[object] = [at, *symbols_of(order)]
    links.extend(awaited for awaited in lane[1][at] if awaited not in done)
    if order.batch is not None:
        links.append(("batch", id(order.batch)))
    return links


def _root_of(root: dict[int, int], at: int) -> int:
    while root[at] != at:
        root[at] = root[root[at]]
        at = root[at]
    return at


def _searched_apart(lane: _Lane, group: tuple[int, ...]) -> _Lane:
    return (*lane[:3], group, lane[4], lane[5], {}, *lane[7:])


def _group_move(lane: _Lane, state: _State) -> Move | None:
    moves = _moves(lane, state)
    if len(moves) <= 1:
        return moves[0] if moves else None
    if _market_orders_pending(lane) > SEARCH_LIMIT:
        return _unsearched(lane, state, moves)
    weighed = _weighed(lane, state, moves)
    if weighed is None:
        return _unsearched(lane, state, moves)
    best = max(weighed)
    tied = [move for value, move in zip(weighed, moves, strict=True) if value == best]
    return min(tied, key=partial(_tie, lane))


def _moves(lane: _Lane, state: _State) -> list[Move]:
    orders, waits, pending = lane[0], lane[1], lane[3]
    done = state[0]
    moves: list[Move] = []
    roomless: list[Move] = []
    for at in pending:
        if at in done or not all(awaited in done for awaited in waits[at]):
            continue
        order = orders[at]
        if order.kind is LaneKind.RESTING:
            if not any(_holds_back(lane, state, behind) for behind in lane[7][at]):
                moves.append((at, _RESTING, _rest(lane, state, order)[0], True))
            continue
        if order.kind is LaneKind.ENTRY:
            moves.append(_entry_move(lane, state, at))
            continue
        move = _market_exit_move(lane, state, at)
        if move is None:
            roomless.append((at, _CUT, 0, True))
        else:
            moves.append(move)
    return moves + roomless


def _market_exit_move(lane: _Lane, state: _State, at: int) -> Move | None:
    order = lane[0][at]
    residuals, counts = state[1], state[2]
    kept = 0 if order.booked.is_exit else _kept_for_exits(lane, state, order)
    count = counts[lane[2][order.symbol]]
    return _exit_move(at, order, residuals[at], count, kept)


def _holds_back(lane: _Lane, state: _State, at: int) -> bool:
    if at in state[0]:
        return False
    if lane[0][at].kind is not LaneKind.EXIT:
        return True
    return _market_exit_move(lane, state, at) is not None


def _rest(
    lane: _Lane, state: _State, order: LaneOrder
) -> tuple[StepCount, tuple[_Rested, ...]]:
    counts = state[2]
    rested = list(state[3])
    fit = 0
    for member in exits_carried(order.booked):
        steps = to_step_count(member.quantity)
        at = lane[2][member.symbol]
        lowest, highest, _, unread, stale, _, _ = counts[at]
        slot = _slot(member)
        if unread:
            kept = steps
        else:
            room = 0 if stale else _room_closed(member.side, lowest, highest)
            if slot < _TRIGGER_SLOT:
                room -= lane[9][(member.symbol, member.side)] + rested[at][slot]
            kept = max(0, min(steps, room))
        held = list(rested[at])
        held[slot] += kept
        rested[at] = (held[0], held[1], held[2], held[3])
        fit += kept
    return fit, tuple(rested)


def _slot(member: BatchableOrderAction) -> int:
    side = 0 if member.side is OrderSide.SELL else 1
    return side if is_limit(member) else side + _TRIGGER_SLOT


def _room_closed(side: OrderSide, lowest: StepCount, highest: StepCount) -> StepCount:
    return max(0, lowest) if side is OrderSide.SELL else max(0, -highest)


def _kept_for_exits(lane: _Lane, state: _State, order: LaneOrder) -> StepCount:
    orders = lane[0]
    done, residuals = state[0], state[1]
    market = sum(
        residuals[at]
        for at in lane[3]
        if at not in done
        and orders[at] is not order
        and orders[at].kind is LaneKind.EXIT
        and orders[at].booked.is_exit
        and orders[at].symbol == order.symbol
        and orders[at].side is order.side
    )
    resting = sum(
        exit_steps_resting(other.booked, order.symbol, order.side)
        for at, other in enumerate(orders)
        if other.kind is LaneKind.RESTING and at not in done
    )
    return market + resting + lane[8][(order.symbol, order.side)]


def _entry_move(lane: _Lane, state: _State, at: int) -> Move:
    order = lane[0][at]
    steps = _entry_steps(order)
    if _gives_room(lane, state, order, steps):
        rank = _GIVING_ENTRY
    elif at in lane[5]:
        rank = _AWAITED_ENTRY
    else:
        rank = _ENTRY
    return (at, rank, steps, False)


def _entry_steps(order: LaneOrder) -> StepCount:
    booked = order.booked
    if not isinstance(booked, FuturesMarketOrderAction):
        raise TypeError(f"{booked} is no market order a lane sends")
    return to_step_count(booked.quantity)


def _gives_room(lane: _Lane, state: _State, entry: LaneOrder, steps: StepCount) -> bool:
    orders = lane[0]
    done, residuals, counts, _ = state
    closing = [
        at
        for at in lane[3]
        if at not in done
        and orders[at].kind is LaneKind.EXIT
        and orders[at].symbol == entry.symbol
        and orders[at].side is not entry.side
    ]
    if not closing:
        return False
    at_symbol = lane[2][entry.symbol]
    before = _room_given(entry.side, counts[at_symbol][2])
    room = _room_given(entry.side, _moved(lane, counts, entry, steps)[at_symbol][2])
    if room <= before:
        return False
    if any(orders[at].capped for at in closing):
        return True
    return room >= sum(residuals[at] for at in closing)


def _room_given(side: OrderSide, filled: StepCount) -> StepCount:
    return max(0, filled) if side is OrderSide.BUY else max(0, -filled)


def _exit_move(
    at: int, order: LaneOrder, residual: StepCount, count: Count, kept: StepCount
) -> Move | None:
    lowest, highest, _, unread, stale, read_failed, in_flight = count
    rank = _piece_rank(order)
    if unread:
        return (at, rank, residual, True) if order.pieces == 0 else None
    if stale:
        return None
    closable = _closable_if_filled(count, order.side)
    room = max(0, closable - kept)
    if room:
        return (at, rank, min(residual, room), True)
    if closable:
        return None
    exact_or_readable = lowest == highest or not in_flight
    if not order.capped and not read_failed and exact_or_readable:
        return (at, _PLAIN, residual, False)
    return None


def _piece_rank(order: LaneOrder) -> int:
    if not order.booked.is_exit:
        return _RO_NO_EXIT
    return _RO_CAPPED if order.capped else _RO_UNCAPPED


def _closable_if_filled(count: Count, side: OrderSide) -> StepCount:
    lowest, highest, filled, _, _, read_failed, in_flight = count
    every_outcome = in_flight or read_failed
    if side is OrderSide.SELL:
        return max(0, lowest if every_outcome else filled)
    return max(0, -(highest if every_outcome else filled))


def _after(lane: _Lane, state: _State, move: Move) -> _Value | None:
    at, rank, _, _ = move
    done, residuals, counts, rested = state
    if rank == _CUT:
        return _value(lane, (done | {at}, residuals, counts, rested))
    order = lane[0][at]
    if rank == _RESTING:
        return _value(
            lane, (done | {at}, residuals, counts, _rest(lane, state, order)[1])
        )
    if order.kind is LaneKind.ENTRY:
        return _answered(lane, state, order, move)
    return _sent(lane, state, order, move)


def _answered(
    lane: _Lane, state: _State, entry: LaneOrder, move: Move
) -> _Value | None:
    at, _, steps, _ = move
    done, residuals, counts, rested = state
    answers = [
        _value(
            lane, (done | {at}, residuals, _moved(lane, counts, entry, fill), rested)
        )
        for fill in _fills(steps)
    ]
    weighed = [answer for answer in answers if answer is not None]
    if len(weighed) < len(answers):
        return None
    count = len(weighed)
    return (
        min(answer[0] for answer in weighed),
        sum(answer[1] for answer in weighed) / count,
        min(answer[2] for answer in weighed),
        sum(answer[3] for answer in weighed) / count,
        min(answer[4] for answer in weighed),
        sum(answer[5] for answer in weighed) / count,
    )


def _sent(lane: _Lane, state: _State, order: LaneOrder, move: Move) -> _Value | None:
    at, _, steps, _ = move
    done, residuals, counts, rested = state
    left = residuals[at] - steps
    unread = counts[lane[2][order.symbol]][3]
    rest = _value(
        lane,
        (
            done | {at} if left <= 0 or unread else done,
            residuals[:at] + (max(0, left),) + residuals[at + 1 :],
            counts if unread else _moved(lane, counts, order, steps),
            rested,
        ),
    )
    if rest is None:
        return None
    delivered = steps if order.booked.is_exit else 0
    return (delivered + rest[0], delivered + rest[1], *rest[2:])


def _value(lane: _Lane, state: _State) -> _Value | None:
    state = _settled(lane, state)
    memo = lane[6]
    known = memo.get(state)
    if known is not None:
        return known
    if len(memo) >= STATE_BUDGET:
        return None
    moves = _moves(lane, state)
    if not moves:
        held, over = _rested_at_the_end(lane, state)
        return (0, 0.0, held, float(held), -over, float(-over))
    weighed = _weighed(lane, state, moves)
    if weighed is None:
        return None
    memo[state] = max(weighed)
    return memo[state]


def _weighed(lane: _Lane, state: _State, moves: Sequence[Move]) -> list[_Value] | None:
    values = [_after(lane, state, move) for move in moves]
    weighed = [value for value in values if value is not None]
    return weighed if len(weighed) == len(values) else None


def _rested_at_the_end(lane: _Lane, state: _State) -> tuple[StepCount, StepCount]:
    held = 0
    over = 0
    symbols = sorted(lane[2], key=lane[2].__getitem__)
    for symbol, count, rested in zip(symbols, state[2], state[3], strict=True):
        for side in _SIDES:
            slot = 0 if side is OrderSide.SELL else 1
            limits, triggers = rested[slot], rested[slot + _TRIGGER_SLOT]
            covered = lane[9][(symbol, side)]
            closable = _closable_at_the_end(count, side, limits + triggers + covered)
            kept = min(limits, max(0, closable - covered))
            kept += min(triggers, closable)
            held += kept
            over += limits + triggers - kept
    return held, over


def _closable_at_the_end(count: Count, side: OrderSide, held: StepCount) -> StepCount:
    lowest, highest, _, unread, stale, _, _ = count
    if unread:
        return held
    return 0 if stale else _room_closed(side, lowest, highest)


def _fills(steps: StepCount) -> tuple[StepCount, ...]:
    return (0, steps // 2, steps) if steps > 1 else (0, steps)


def _closed(
    lane: _Lane, counts: tuple[Count, ...], order: LaneOrder
) -> tuple[Count, ...]:
    at = lane[2][order.symbol]
    lowest, highest, filled, unread, stale, read_failed, in_flight = counts[at]
    booked = order.booked
    ratio = booked.closing_ratio if isinstance(booked, ClosePositionAction) else 1.0
    count: Count = (
        lowest - int(lowest * ratio),
        highest - int(highest * ratio),
        filled - int(filled * ratio),
        unread,
        stale,
        read_failed,
        in_flight,
    )
    return counts[:at] + (count,) + counts[at + 1 :]


def _moved(
    lane: _Lane, counts: tuple[Count, ...], order: LaneOrder, steps: StepCount
) -> tuple[Count, ...]:
    at = lane[2][order.symbol]
    lowest, highest, filled, unread, stale, read_failed, in_flight = counts[at]
    signed = steps if order.side is OrderSide.BUY else -steps
    if lowest != highest and not (unread or stale or read_failed or in_flight):
        lowest = highest = filled
    count: Count = (
        lowest + signed,
        highest + signed,
        filled + signed,
        unread,
        stale,
        read_failed,
        in_flight,
    )
    return counts[:at] + (count,) + counts[at + 1 :]


def _market_orders_pending(lane: _Lane) -> int:
    return sum(1 for at in lane[3] if lane[0][at].kind in _MARKET)


def _unsearched(lane: _Lane, state: _State, moves: Sequence[Move]) -> Move:
    first = min(moves, key=partial(_unsearched_order, lane))
    return _keeping_room(lane, state, first, moves)


def _unsearched_order(
    lane: _Lane, move: Move
) -> tuple[bool, bool, tuple[int, str, str, StepCount, bool, int]]:
    rank = move[1]
    return (rank == _CUT, rank == _RESTING, _tie(lane, move))


def _keeping_room(
    lane: _Lane, state: _State, move: Move, moves: Sequence[Move]
) -> Move:
    if move[3]:
        return move
    order = lane[0][move[0]]
    opposite = [
        other
        for other in moves
        if lane[0][other[0]].kind in _MARKET
        and lane[0][other[0]].symbol == order.symbol
        and lane[0][other[0]].side is order.side.opposite
    ]
    by_profile = partial(_profile_key, lane)
    plain = sorted((other for other in opposite if other[1] == _PLAIN), key=by_profile)
    entries = sorted(
        (other for other in opposite if lane[0][other[0]].kind is LaneKind.ENTRY),
        key=by_profile,
    )
    giving = [*plain, *(entries if order.kind is LaneKind.ENTRY else [])]
    if not giving or not _takes_room_for_good(lane, state, move, plain):
        return move
    return giving[0]


def _profile_key(lane: _Lane, move: Move) -> tuple[str, str, StepCount, int]:
    _, tag, side, size, _, index = _tie(lane, move)
    return (tag, side, size, index)


def _takes_room_for_good(
    lane: _Lane, state: _State, move: Move, plain: Sequence[Move]
) -> bool:
    orders = lane[0]
    done, residuals, counts, _ = state
    at, _, steps, _ = move
    order = orders[at]
    side = order.side
    capped = [
        other
        for other in lane[3]
        if other not in done
        and orders[other].kind is LaneKind.EXIT
        and orders[other].capped
        and orders[other].symbol == order.symbol
    ]
    needed = sum(
        residuals[other]
        for other in capped
        if orders[other].side is side and at not in _reached(lane[1], (other,))
    )
    if not needed:
        return False
    taken = sum(residuals[other] for other in capped if orders[other].side is not side)
    given = sum(other[2] for other in plain)
    count = counts[lane[2][order.symbol]]
    unread, stale = count[3], count[4]
    closable = 0 if unread or stale else _closable_if_filled(count, side)
    spare = closable + given - needed
    return steps > taken + max(0, spare)


def _tie(lane: _Lane, move: Move) -> tuple[int, str, str, StepCount, bool, int]:
    at, rank = move[0], move[1]
    order = lane[0][at]
    booked = order.booked
    if isinstance(booked, FuturesMarketOrderAction):
        side, size = booked.side.value, to_step_count(booked.quantity)
    else:
        side, size = "", 0
    tags = (carried.tag or "" for carried in orders_carried(booked))
    awaited = at in lane[4]
    first_if_awaited = order.kind is LaneKind.ENTRY or rank in _PIECES
    return (
        rank,
        min(tags, default=booked.tag or ""),
        side,
        size,
        not awaited if first_if_awaited else awaited,
        order.index,
    )
