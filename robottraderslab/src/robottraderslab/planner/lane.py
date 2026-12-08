import logging
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain

from robottraderslab._internal import profile_of
from robottraderslab_core import Symbol
from robottraderslab_core.engine import (
    AccountProtocol,
    StepCount,
    to_quantity,
    to_step_count,
)
from robottraderslab_core.exchanges import (
    ActionResult,
    BaseExchangeAction,
    OrderOutcome,
    OrderSide,
)
from robottraderslab_core.futures import (
    FuturesMarketOrderAction,
    FuturesOrderBatchAction,
)

from .lane_order import LaneKind, LaneOrder, Step, is_eligible
from .lane_search import as_step, best_move, is_cut
from .ledger import Ledger
from .resting import exit_steps_resting, log_cut, orders_carried
from .sending import confirm_position, send_call

logger = logging.getLogger(__name__)
_READ_FIRST: StepCount = 0


@dataclass(kw_only=True, slots=True)
class LaneAction(BaseExchangeAction):
    """The market orders, closes, cancels and resting exits of one account, each sized from its symbol's ledger when sent.

    Attributes:
        account: The account the orders are booked on.
        orders: The lane's orders, in booking order.
        account_orders: The orders of every lane of the account in the
            cycle, read to tell whether an exit sized from a ledger is still
            to send.
        ledgers: The ledger of each symbol of the account, shared by the
            account's lanes of the cycle.
        open_orders_known: Whether the account's snapshot lists the orders
            resting as the cycle opened.
        unanchored: The symbols of the account whose tracked positions the
            engine cannot tie to the venue's, whose exits send no plain part.
        retries: The attempts of each call and the base delay of its
            retries, in seconds.
    """

    account: AccountProtocol
    orders: list[LaneOrder]
    account_orders: Sequence[LaneOrder]
    ledgers: Mapping[Symbol, Ledger]
    open_orders_known: bool
    unanchored: frozenset[Symbol]
    retries: tuple[int, float]

    async def execute(self) -> ActionResult:
        """Send the lane's orders in the order the rule picks, until none is left.

        An exit the rule cuts while a read of the position may set a range
        that would give it room waits for that read, made first. A step that
        changes nothing, or an internal error, ends the lane early,
        logged at ERROR naming the orders left unsent.

        Returns:
            Every order the venue accepted, those accepted before an early end
            included.
        """
        outcomes: list[OrderOutcome] = []
        try:
            await self._send_all(outcomes)
        except Exception as error:
            for ledger in self.ledgers.values():
                ledger.mark_stale()
            logger.error(
                "%s: the exits planner stopped on an internal error, so the orders "
                "left are not sent: %s; %s",
                self.account.name,
                _unsent(self.orders, outcomes),
                error,
            )
        return ActionResult(orders=tuple(outcomes))

    def _next_step(self) -> Step | None:
        while (step := _closing(self.orders)) is None:
            move = best_move(self.orders, self.ledgers, self.account_orders)
            if move is None:
                _report_unsent(self.orders)
                return None
            if not is_cut(move):
                return as_step(move, self.orders)
            cut = self.orders[move[0]]
            if _a_read_may_give_room(cut, self.ledgers[cut.symbol]):
                return (cut, _READ_FIRST, True)
            log_cut(cut.booked, cut.residual)
            cut.done = True
        return step

    async def _send_all(self, outcomes: list[OrderOutcome]) -> None:
        while (step := self._next_step()) is not None:
            progress = _progress(self.orders, self.ledgers)
            await self._take(step, outcomes)
            if _progress(self.orders, self.ledgers) == progress:
                logger.error(
                    "%s: the exits planner made no progress, so the orders left are "
                    "not sent: %s",
                    self.account.name,
                    _unsent(self.orders, outcomes),
                )
                return

    async def _take(self, step: Step, outcomes: list[OrderOutcome]) -> None:
        order = step[0]
        if _needs_confirming(step, self.ledgers):
            await confirm_position(
                self.account, order.symbol, self.ledgers, self.retries
            )
            return
        call = call_from(step, self.orders, self.ledgers, self.open_orders_known)
        await send_call(
            call,
            self.account,
            self.account_orders,
            self.ledgers,
            self.unanchored,
            self.retries,
            outcomes,
        )


def next_step(
    orders: Sequence[LaneOrder],
    ledgers: Mapping[Symbol, Ledger],
    account_orders: Sequence[LaneOrder],
) -> Step | None:
    """Return the order the rule sends next, the steps to send and whether they go reduce-only.

    A close or a cancel whose waits are met goes first, then the first move
    of the completion that delivers the most exit steps (`best_move`), a
    market order or a resting exit.

    Args:
        orders: The lane's orders.
        ledgers: The ledger of each symbol of the lane's account.
        account_orders: The orders of every lane of the account in the
            cycle, whose exits still to send keep their room from an order
            booked as no exit.

    Returns:
        None when no order can be sent: every pending order waits, or the
        search cuts an exit.
    """
    step = _closing(orders)
    if step is not None:
        return step
    move = best_move(orders, ledgers, account_orders)
    if move is None or is_cut(move):
        return None
    return as_step(move, orders)


def call_from(
    step: Step,
    orders: Sequence[LaneOrder],
    ledgers: Mapping[Symbol, Ledger],
    open_orders_known: bool,
) -> list[Step]:
    """Return the orders sent in one call with the step the rule chose.

    A call carries, beside the step, the other orders of the step's batch
    whose size and acceptance hold whatever order the venue judges the
    call's orders in: reduce-only pieces whose sum per symbol and side lies
    within what the symbol's ledger closes, save a piece beyond what every
    outcome leaves closable on a range a read of the position can set,
    which goes in a later call behind that read, one a symbol while reduce-only
    limits rest on it or may, entries that take none of the room an exit of
    the lane still has to send on their symbol, which the venue judges
    after the call's reduce-only pieces, and the batch's resting members
    that ride. A plain
    piece, a close, a cancel and what rests behind its symbol's orders go
    alone.

    Args:
        step: The order the rule chose, its steps and its reduce-only flag.
        orders: The lane's orders.
        ledgers: The ledger of each symbol of the lane's account.
        open_orders_known: Whether the account's snapshot lists the orders
            resting as the cycle opened.
    """
    first, steps, reduce_only = step
    batch = first.batch
    plain_part = first.kind is LaneKind.EXIT and not reduce_only
    if batch is None or first.kind not in (LaneKind.ENTRY, LaneKind.EXIT) or plain_part:
        return [step]
    peers = [
        order
        for order in orders
        if order.batch is batch and order is not first and is_eligible(order)
    ]
    counted = {symbol: ledger.copy() for symbol, ledger in ledgers.items()}
    call = [step]
    if first.kind is LaneKind.EXIT:
        counted[first.symbol].move(first.side, steps)
    outside, resting = _others_still_to_send(orders, batch)
    call.extend(
        _reducing_peers(peers, outside, resting, call, counted, open_orders_known)
    )
    call.extend(_entry_peers(peers, call, orders))
    call.extend(
        (order, 0, True)
        for order in orders
        if order.batch is batch and order.rides and not order.done
    )
    return call


def _others_still_to_send(
    orders: Iterable[LaneOrder], batch: FuturesOrderBatchAction
) -> tuple[list[LaneOrder], list[LaneOrder]]:
    pending = [order for order in orders if not order.done]
    outside = [
        order
        for order in pending
        if order.batch is not batch and order.kind is LaneKind.EXIT
    ]
    return outside, [order for order in pending if order.kind is LaneKind.RESTING]


def _needs_confirming(step: Step, ledgers: Mapping[Symbol, Ledger]) -> bool:
    order, steps, reduce_only = step
    if order.kind is not LaneKind.EXIT:
        return False
    ledger = ledgers[order.symbol]
    if not reduce_only:
        return not ledger.is_confirmed
    if steps == _READ_FIRST:
        return True
    return ledger.is_resolvable and steps > ledger.closable(order.side)


def _closing(orders: Iterable[LaneOrder]) -> Step | None:
    steps: list[Step] = [
        (order, 0, True)
        for order in orders
        if order.kind in (LaneKind.CLOSE, LaneKind.CANCEL) and is_eligible(order)
    ]
    return min(steps, key=_reducing_key, default=None)


def _a_read_may_give_room(order: LaneOrder, ledger: Ledger) -> bool:
    lowest, highest = ledger.count()[:2]
    best = max(0, highest) if order.side is OrderSide.SELL else max(0, -lowest)
    return ledger.is_resolvable and best > 0


def _reducing_key(step: Step) -> tuple[bool, bool, bool, str, str, StepCount, int]:
    order = step[0]
    return (
        order.kind is LaneKind.EXIT,
        not order.booked.is_exit,
        not order.capped,
        *_profile_key(order),
    )


def _profile_key(order: LaneOrder) -> tuple[str, str, StepCount, int]:
    booked = order.booked
    if isinstance(booked, FuturesMarketOrderAction):
        return (
            booked.tag or "",
            booked.side.value,
            to_step_count(booked.quantity),
            order.index,
        )
    tags = (carried.tag or "" for carried in orders_carried(booked))
    return (min(tags, default=booked.tag or ""), "", 0, order.index)


def _reducing_peers(
    peers: Sequence[LaneOrder],
    outside: Sequence[LaneOrder],
    resting: Sequence[LaneOrder],
    call: Sequence[Step],
    counted: Mapping[Symbol, Ledger],
    open_orders_known: bool,
) -> list[Step]:
    pieces: list[Step] = []
    reduced = {order.symbol for order, _, reduce_only in call if reduce_only}
    exits = [order for order in peers if order.kind is LaneKind.EXIT]
    for order in sorted(
        exits, key=lambda exit_order: _reducing_key((exit_order, 0, True))
    ):
        ledger = counted[order.symbol]
        one_a_call = not open_orders_known or ledger.holds_resting_limits
        if one_a_call and order.symbol in reduced:
            continue
        if _takes_room_an_exit_outside_needs(order, outside, ledger):
            continue
        piece = _reducing_piece(order, ledger)
        if not order.booked.is_exit:
            pending = [*outside, *exits, *resting, *(sent for sent, _, _ in call)]
            kept = _kept_for_exits(order, pending, [*call, *pieces])
            kept += ledger.held_resting(order.side)
            piece = min(piece, max(0, ledger.closable_if_filled(order.side) - kept))
        if _needs_confirming((order, piece, True), counted):
            continue
        if piece:
            ledger.move(order.side, piece)
            reduced.add(order.symbol)
            pieces.append((order, piece, True))
    return pieces


def _takes_room_an_exit_outside_needs(
    order: LaneOrder, outside: Iterable[LaneOrder], ledger: Ledger
) -> bool:
    key = _reducing_key((order, 0, True))
    ahead = sum(
        _reducing_piece(other, ledger)
        for other in outside
        if other.symbol == order.symbol
        and other.side is order.side
        and _reducing_key((other, 0, True)) < key
        and not _waits_on(other, order)
    )
    return ahead > 0 and ahead + _reducing_piece(
        order, ledger
    ) > ledger.closable_if_filled(order.side)


def _kept_for_exits(
    order: LaneOrder, pending: Iterable[LaneOrder], sent: Iterable[Step]
) -> StepCount:
    pieces = {id(each): steps for each, steps, _ in sent}
    distinct = {id(other): other for other in pending}
    market = sum(
        other.residual - pieces.get(id(other), 0)
        for other in distinct.values()
        if other is not order
        and other.kind is LaneKind.EXIT
        and other.booked.is_exit
        and other.symbol == order.symbol
        and other.side is order.side
    )
    resting = sum(
        exit_steps_resting(other.booked, order.symbol, order.side)
        for other in distinct.values()
        if other.kind is LaneKind.RESTING
    )
    return market + resting


def _reducing_piece(order: LaneOrder, ledger: Ledger) -> StepCount:
    if ledger.is_unread:
        return order.residual if order.pieces == 0 else 0
    return min(order.residual, ledger.closable_if_filled(order.side))


def _waits_on(order: LaneOrder, awaited: LaneOrder) -> bool:
    return id(awaited) in _awaited_by([order])


def _awaited_by(exits: Iterable[LaneOrder]) -> set[int]:
    awaited: set[int] = set()
    stack = list(chain.from_iterable(order.waits_on for order in exits))
    while stack:
        order = stack.pop()
        if id(order) not in awaited:
            awaited.add(id(order))
            stack.extend(order.waits_on)
    return awaited


def _entry_peers(
    peers: Sequence[LaneOrder], call: Sequence[Step], orders: Iterable[LaneOrder]
) -> list[Step]:
    sent = {id(order): steps for order, steps, _ in call}
    still_closing = {
        (order.symbol, order.side)
        for order in orders
        if order.kind is LaneKind.EXIT
        and not order.done
        and order.residual > sent.get(id(order), 0)
    }
    return [
        _as_entry_step(order)
        for order in peers
        if order.kind is LaneKind.ENTRY and not _takes_room(order, still_closing)
    ]


def _as_entry_step(order: LaneOrder) -> Step:
    booked = order.booked
    if not isinstance(booked, FuturesMarketOrderAction):
        raise TypeError(f"{booked} is no market order a lane sends")
    return (order, to_step_count(booked.quantity), False)


def _takes_room(entry: LaneOrder, closing: set[tuple[Symbol, OrderSide]]) -> bool:
    return (entry.symbol, entry.side) in closing


def _report_unsent(orders: Iterable[LaneOrder]) -> None:
    for order in orders:
        if not order.done:
            order.done = True
            logger.warning(
                "%s: the %s of %s is not sent, since the orders it waits on were not",
                order.symbol,
                order.kind.value,
                profile_of(order.booked),
            )


def _progress(
    orders: Iterable[LaneOrder], ledgers: Mapping[Symbol, Ledger]
) -> tuple[tuple[object, ...], ...]:
    return (
        *((order.done, order.residual, order.pieces) for order in orders),
        *(
            (
                ledger.is_confirmed,
                ledger.is_stale,
                ledger.is_resolvable,
                ledger.read_failed,
            )
            for ledger in ledgers.values()
        ),
    )


def _unsent(orders: Iterable[LaneOrder], accepted: Iterable[OrderOutcome]) -> str:
    placed = {outcome.placement.client_order_id for outcome in accepted} - {None}
    left = [order for order in orders if not order.done]
    for order in left:
        order.done = True
    return (
        ", ".join(_named_left(order) for order in left if _still_owed(order, placed))
        or "none"
    )


def _still_owed(order: LaneOrder, placed: Collection[str | None]) -> bool:
    if order.kind is LaneKind.EXIT:
        return order.residual > 0
    return not any(
        carried.client_order_id in placed for carried in orders_carried(order.booked)
    )


def _named_left(order: LaneOrder) -> str:
    named = f"{order.kind.value} of {profile_of(order.booked)} on {order.symbol}"
    if order.kind is LaneKind.EXIT:
        return f"{named} ({to_quantity(order.residual)} left)"
    return named
