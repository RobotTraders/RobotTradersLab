import asyncio
import logging
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import chain
from typing import TypeGuard

from robottraderslab._internal import is_immediate
from robottraderslab_core import Symbol
from robottraderslab_core.engine import (
    BASE_DELAY_SECONDS,
    MAX_ATTEMPTS,
    AccountProtocol,
    AccountRequirement,
    ActionID,
    StepCount,
    position_steps,
    to_step_count,
)
from robottraderslab_core.exceptions import ExchangeRecoverableError
from robottraderslab_core.exchanges import (
    BaseExchangeAction,
    OrderProtocol,
    OrderType,
    PositionSnapshot,
    tag_of,
)
from robottraderslab_core.futures import (
    BatchableOrderAction,
    CancelOrdersForSymbolAction,
    ClosePositionAction,
    FuturesMarketOrderAction,
    FuturesOrderBatchAction,
    FuturesOrderModifyAction,
)
from robottraderslab_core.strategies import (
    AccountSnapshots,
    BookKeeper,
    StrategyRequirements,
)

from .lane import LaneAction
from .lane_order import LaneKind, LaneOrder, symbols_of
from .ledger import Ledger
from .resting import (
    exits_carried,
    fits_whole,
    orders_carried,
    reduce_only_resting,
    rest_counted,
)

logger = logging.getLogger(__name__)

type _Waits = tuple[ActionID, ...] | None


async def plan_sends(
    requirements: StrategyRequirements,
    account_snapshots: AccountSnapshots,
    bookkeeper: BookKeeper,
    *,
    max_attempts: int = MAX_ATTEMPTS,
    base_delay: float = BASE_DELAY_SECONDS,
) -> None:
    """Size and order the exits of each account that books one, as they are sent.

    For each account that books an exit, its market orders, its closes at
    market, its cancels of a symbol booked without `after` and its resting
    exits go into a lane: one action that sends them by the planner's rule,
    each sized from what the venue holds on its symbol as the earlier
    answers left it. An account that books no exit keeps its book as booked.

    The rule, among the orders whose `after` is met: a close or a cancel
    first; then the first order of the completion that sends the most exit
    steps at market, each entry weighed by its worst answer (nothing, half
    or all of it filled) and the lane choosing again after every answer,
    then whose resting exits still hold the most once every order is sent.
    A resting exit booked without `after` waits for its profile's market
    orders booked before it on its symbols, and one booked without `after`
    or with `after=()` holds its profile's later orders booked without
    `after` behind it, save an exit closing the other side of the position;
    one booked `after` an order of the lane holds none.
    The orders linked by a symbol, a wait or a batch are
    weighed as one group, apart from the others; past nine market orders or
    2000 states weighed in a group, its order is the first by rank, a resting
    exit behind the market orders that may go, save an entry or a plain
    part that would take for good the room the capped exits of its side
    still need, which goes behind the other side's plain part or entry. An exit's reduce-only piece is what the position closes,
    its plain part goes once nothing more reduces on its side and a read of
    the position during the cycle falls within what the planner counts, a
    resting exit rests what the position closes on its side at its turn,
    and an order booked as no exit leaves the room of every exit of its
    side still to send and delivers nothing. In a group weighed whole no
    exit is cut while a completion delivers it, past the bound none while an
    order of its group can be sent, and an exit is cut one WARNING at a
    time. Ties go to the exits that send no plain part, then to the profile
    whose tag sorts first. Every order booked after a close of
    its symbol is sent after it. On a position the planner read, after a
    fill of an accepted order that cannot be read, a part of an exit,
    reduce-only or plain, beyond what every outcome leaves closable goes
    only behind a read of the position that sets the count. When that read
    fails, what every outcome leaves closable goes reduce-only and the rest
    is cut. The orders of one booked batch go in as few calls as keep each
    order's size and acceptance whatever order the venue judges them in.

    Args:
        requirements: What the strategy declared in `setup`.
        account_snapshots: The snapshots read for this candle.
        bookkeeper: Collector whose booked actions and waits are replaced.
        max_attempts: Total attempts of a call of a lane and of a position
            read.
        base_delay: Base retry delay in seconds, doubled on each retry.

    Raises:
        ExchangeCriticalError: If the venue is unusable on a position read.
    """
    booked = bookkeeper.list_actions()
    accounts = _accounts_with_exits(requirements, booked)
    if not accounts:
        return
    retries = (max_attempts, base_delay)
    unanchored = _unanchored_symbols(requirements)
    lanes = await asyncio.gather(
        *(
            _account_lane(requirement, booked, account_snapshots, unanchored, retries)
            for requirement in accounts
        )
    )
    units = _units(booked, bookkeeper.declared_waits(), lanes)
    actions, waits = _segments(units, {lane.account.name: lane for lane in lanes})
    bookkeeper._replace_with_waits(actions, waits)


@dataclass(slots=True)
class _AccountLane:
    account: AccountProtocol
    ledgers: dict[Symbol, Ledger]
    worst: dict[Symbol, Ledger]
    fits: dict[ActionID, bool]
    alone: frozenset[ActionID]
    orders: list[LaneOrder]
    open_orders_known: bool
    unanchored: frozenset[Symbol]
    retries: tuple[int, float]


@dataclass(slots=True)
class _Unit:
    origin: ActionID
    waits: _Waits
    action: BaseExchangeAction | None = None
    order: LaneOrder | None = None
    lane: _AccountLane | None = None


def _accounts_with_exits(
    requirements: StrategyRequirements, booked: Sequence[BaseExchangeAction]
) -> list[AccountRequirement]:
    return [
        requirement
        for requirement in requirements.account._get_all()
        if any(
            requirement.account._books(action) and _books_exit(action)
            for action in booked
        )
    ]


def _books_exit(action: BaseExchangeAction) -> bool:
    if isinstance(action, ClosePositionAction) and action.limit_price is None:
        return True
    return any(order.closes_exposure for order in orders_carried(action))


def _unanchored_symbols(requirements: StrategyRequirements) -> set[tuple[str, Symbol]]:
    unanchored: set[tuple[str, Symbol]] = set()
    for tracked, symbols in requirements.tracker._unanchored():
        unanchored.update((tracked.account.name, symbol) for symbol in symbols)
    return unanchored


async def _account_lane(
    requirement: AccountRequirement,
    booked: Sequence[BaseExchangeAction],
    account_snapshots: AccountSnapshots,
    unanchored: Iterable[tuple[str, Symbol]],
    retries: tuple[int, float],
) -> _AccountLane:
    account = requirement.account
    own = [action for action in booked if account._books(action)]
    ledgers = await _ledgers(requirement, own, account_snapshots, retries)
    open_orders = account_snapshots._open_orders_of(account)
    _count_resting_limits(ledgers, open_orders or [], _replaced_ids(own))
    worst = _worst_ledgers(ledgers, own)
    return _AccountLane(
        account=account,
        ledgers=ledgers,
        worst=worst,
        fits=_resting_fits(own, ledgers, worst),
        alone=_resting_alone_on_their_symbols(own),
        orders=[],
        open_orders_known=open_orders is not None,
        unanchored=frozenset(
            symbol for name, symbol in unanchored if name == account.name
        ),
        retries=retries,
    )


async def _ledgers(
    requirement: AccountRequirement,
    own: Sequence[BaseExchangeAction],
    account_snapshots: AccountSnapshots,
    retries: tuple[int, float],
) -> dict[Symbol, Ledger]:
    account = requirement.account
    symbols = {*requirement.symbols, *(action.symbol for action in own)}
    known = account_snapshots._positions_of(account)
    declared = set(requirement.symbols) if known is not None else set()
    margin_bound = {
        order.symbol
        for order in chain.from_iterable(map(exits_carried, own))
        if not order.reduce_only and order.denial is None
    }
    unread = sorted(margin_bound - declared, key=str)
    read = await _read_positions(account, unread, retries)
    ledgers = {
        symbol: Ledger(_start_steps(symbol, (known, declared), (read, set(unread))))
        for symbol in symbols
    }
    if read is not None:
        for symbol in unread:
            ledgers[symbol].confirm(position_steps(read.get(symbol)))
    return ledgers


def _start_steps(
    symbol: Symbol,
    snapshot: tuple[Mapping[Symbol, PositionSnapshot] | None, set[Symbol]],
    reading: tuple[Mapping[Symbol, PositionSnapshot] | None, set[Symbol]],
) -> StepCount | None:
    known, declared = snapshot
    read, unread = reading
    if symbol in declared and known is not None:
        positions = known
    elif symbol in unread and read is not None:
        positions = read
    else:
        return None
    return position_steps(positions.get(symbol))


async def _read_positions(
    account: AccountProtocol, symbols: Sequence[Symbol], retries: tuple[int, float]
) -> Mapping[Symbol, PositionSnapshot] | None:
    if not symbols:
        return {}
    max_attempts, base_delay = retries
    try:
        return await account._read_positions(
            symbols, max_attempts=max_attempts, base_delay=base_delay
        )
    except ExchangeRecoverableError as error:
        logger.warning(
            "%s: the positions on %s could not be read, so its exits go out "
            "reduce-only as booked: %s",
            account.name,
            ", ".join(map(str, symbols)),
            error,
        )
        return None


def _replaced_ids(own: Iterable[BaseExchangeAction]) -> set[str]:
    modifications = chain.from_iterable(
        action.modifications
        for action in own
        if isinstance(action, FuturesOrderModifyAction)
    )
    return {modification.order_id for modification in modifications}


def _count_resting_limits(
    ledgers: Mapping[Symbol, Ledger],
    open_orders: Iterable[OrderProtocol],
    replaced: set[str],
) -> None:
    for order in open_orders:
        side = order.side
        quantity = order.remaining_quantity
        if (
            order.kind is OrderType.LIMIT
            and order.reduce_only
            and side is not None
            and quantity is not None
            and order.symbol in ledgers
            and order.order_id not in replaced
        ):
            ledgers[order.symbol].found_resting(
                tag_of(order.client_order_id), side, to_step_count(quantity)
            )


def _resting_fits(
    own: Iterable[BaseExchangeAction],
    ledgers: Mapping[Symbol, Ledger],
    worst: Mapping[Symbol, Ledger],
) -> dict[ActionID, bool]:
    resting = [
        (at, rest)
        for at, action in enumerate(own)
        if (rest := _resting_part(action)) is not None
    ]
    fits: dict[ActionID, bool] = {}
    for _, rest in sorted(resting, key=lambda each: (_tag_key(each[1]), each[0])):
        fits[rest.id] = fits_whole(rest, ledgers, worst)
        if fits[rest.id]:
            rest_counted(rest, ledgers)
    return fits


def _resting_alone_on_their_symbols(
    own: Iterable[BaseExchangeAction],
) -> frozenset[ActionID]:
    resting = [rest for rest in map(_resting_part, own) if rest is not None]
    seen: dict[Symbol, int] = {}
    for rest in resting:
        for symbol in {order.symbol for order in orders_carried(rest)}:
            seen[symbol] = seen.get(symbol, 0) + 1
    return frozenset(
        rest.id
        for rest in resting
        if all(seen[order.symbol] == 1 for order in orders_carried(rest))
    )


def _resting_part(action: BaseExchangeAction) -> BaseExchangeAction | None:
    if isinstance(action, FuturesOrderBatchAction):
        resting = sorted(
            (order for order in action.orders if not is_immediate(order)),
            key=_member_tag,
        )
        whole = len(resting) == len(action.orders)
        if not resting or (whole and not _books_exit(action)):
            return None
        rest = replace(action, orders=resting, symbol=resting[0].symbol)
        rest.id = action.id
        return rest
    if _is_market_action(action) or isinstance(action, ClosePositionAction):
        return None
    return action if _books_exit(action) else None


def _member_tag(order: BatchableOrderAction) -> str:
    return order.tag or ""


def _tag_key(action: BaseExchangeAction) -> str:
    return min((tag or "" for tag in _carried_tags(action)), default="")


def _carried_tags(action: BaseExchangeAction) -> set[str | None]:
    return {order.tag for order in orders_carried(action)} or {action.tag}


def _worst_ledgers(
    ledgers: Mapping[Symbol, Ledger], own: Iterable[BaseExchangeAction]
) -> dict[Symbol, Ledger]:
    worst = {symbol: ledger.copy() for symbol, ledger in ledgers.items()}
    for action in own:
        if isinstance(action, ClosePositionAction) and action.limit_price is None:
            worst[action.symbol].mark_stale()
        for order in orders_carried(action):
            if is_immediate(order):
                worst[order.symbol].widen(order.side, to_step_count(order.quantity))
    return worst


def _is_market_action(
    action: BaseExchangeAction,
) -> TypeGuard[FuturesMarketOrderAction]:
    return isinstance(action, FuturesMarketOrderAction) and is_immediate(action)


def _units(
    booked: Sequence[BaseExchangeAction],
    declared: Mapping[ActionID, tuple[ActionID, ...]],
    lanes: Sequence[_AccountLane],
) -> list[_Unit]:
    units: list[_Unit] = []
    for action in booked:
        waits = declared.get(action.id)
        lane = next((lane for lane in lanes if lane.account._books(action)), None)
        if lane is None:
            units.append(_Unit(action.id, waits, action=action))
            continue
        for order in _lowered(action, waits, lane, len(units)):
            units.append(
                _Unit(action.id, waits, order=order, lane=lane)
                if isinstance(order, LaneOrder)
                else _Unit(action.id, waits, action=order)
            )
    return units


def _lowered(
    action: BaseExchangeAction, waits: _Waits, lane: _AccountLane, index: int
) -> list[LaneOrder | BaseExchangeAction]:
    follows_all = waits is None
    if isinstance(action, FuturesOrderBatchAction):
        return _lowered_batch(action, lane, index, follows_all)
    if _is_market_action(action):
        return [_market_order(action, None, lane, index, follows_all)]
    if isinstance(action, ClosePositionAction) and action.limit_price is None:
        return [LaneOrder(action, index, LaneKind.CLOSE, follows_all=follows_all)]
    if isinstance(action, CancelOrdersForSymbolAction) and follows_all:
        return [LaneOrder(action, index, LaneKind.CANCEL, follows_all=True)]
    if _books_exit(action):
        return [_resting_or_kept(action, None, lane, index, follows_all)]
    return [action]


def _lowered_batch(
    batch: FuturesOrderBatchAction, lane: _AccountLane, index: int, follows_all: bool
) -> list[LaneOrder | BaseExchangeAction]:
    market = [order for order in batch.orders if is_immediate(order)]
    if not market:
        rest = _resting_part(batch)
        if rest is not None:
            return [_resting_or_kept(rest, None, lane, index, follows_all)]
        return [batch]
    lowered: list[LaneOrder | BaseExchangeAction] = [
        _market_order(order, batch, lane, index + at, follows_all)
        for at, order in enumerate(market)
        if isinstance(order, FuturesMarketOrderAction)
    ]
    rest = _resting_part(batch)
    if rest is not None:
        lowered.append(
            _resting_or_kept(rest, batch, lane, index + len(market), follows_all)
        )
    return lowered


def _market_order(
    order: FuturesMarketOrderAction,
    batch: FuturesOrderBatchAction | None,
    lane: _AccountLane,
    index: int,
    follows_all: bool,
) -> LaneOrder:
    if not _is_market_exit(order):
        return LaneOrder(
            order, index, LaneKind.ENTRY, batch=batch, follows_all=follows_all
        )
    return LaneOrder(
        order,
        index,
        LaneKind.EXIT,
        capped=order.reduce_only or order.symbol in lane.unanchored,
        residual=to_step_count(order.quantity),
        batch=batch,
        follows_all=follows_all,
    )


def _is_market_exit(order: BatchableOrderAction) -> bool:
    return is_immediate(order) and order.closes_exposure


def _resting_or_kept(
    action: BaseExchangeAction,
    batch: FuturesOrderBatchAction | None,
    lane: _AccountLane,
    index: int,
    follows_all: bool,
) -> LaneOrder | BaseExchangeAction:
    fits = lane.fits[action.id]
    if fits and batch is None and action.id in lane.alone:
        return reduce_only_resting(action)
    return LaneOrder(
        action,
        index,
        LaneKind.RESTING,
        batch=batch,
        rides=fits,
        follows_all=follows_all,
    )


def _segments(
    units: Iterable[_Unit], lanes: Mapping[str, _AccountLane]
) -> tuple[list[BaseExchangeAction], dict[ActionID, tuple[ActionID, ...]]]:
    segmenting = _Segmenting(lanes)
    for unit in units:
        segmenting.add(unit)
    for account in list(segmenting.open_lanes):
        segmenting.close(account)
    return [
        action for action in segmenting.emitted if action is not None
    ], segmenting.waits


@dataclass(slots=True)
class _Segmenting:
    lanes: Mapping[str, _AccountLane]
    emitted: list[BaseExchangeAction | None] = field(default_factory=list)
    waits: dict[ActionID, tuple[ActionID, ...]] = field(default_factory=dict)
    carriers: dict[ActionID, list[ActionID]] = field(default_factory=dict)
    open_lanes: dict[str, list[_Unit]] = field(default_factory=dict)
    placed_at: dict[str, int] = field(default_factory=dict)
    late: set[str] = field(default_factory=set)
    passed: dict[str, set[ActionID]] = field(default_factory=dict)
    last_lane: dict[str, ActionID] = field(default_factory=dict)
    seen: list[ActionID] = field(default_factory=list)

    def add(self, unit: _Unit) -> None:
        if unit.order is not None and unit.lane is not None:
            self._join(unit, unit.lane.account.name)
        else:
            self._emit(unit)
        self.seen.append(unit.origin)

    def close(self, account: str) -> None:
        lane_units = self.open_lanes.pop(account)
        self.passed.pop(account)
        lane = _lane_of(lane_units, self.lanes[account])
        lane_waits = _lane_waits(lane_units, self.carriers, self.last_lane.get(account))
        for unit in lane_units:
            self.carriers.setdefault(unit.origin, []).append(lane.id)
        if lane_waits is not None:
            self.waits[lane.id] = lane_waits
        self.last_lane[account] = lane.id
        placed_at = self.placed_at.pop(account)
        if account in self.late:
            self.late.discard(account)
            self.emitted.append(lane)
        else:
            self.emitted[placed_at] = lane

    def _close_lanes_holding(self, origins: set[ActionID], kept: str | None) -> bool:
        closed = False
        for account, lane_units in list(self.open_lanes.items()):
            if account != kept and any(unit.origin in origins for unit in lane_units):
                self.close(account)
                closed = True
        return closed

    def _emit(self, unit: _Unit) -> None:
        if unit.action is None:
            raise TypeError("a unit carries an action or an order")
        depends = set(self.seen) if unit.waits is None else {*unit.waits, unit.origin}
        self._close_lanes_holding(depends, None)
        if unit.waits is not None:
            self.waits[unit.action.id] = _carried(
                (*unit.waits, *self.carriers.get(unit.origin, ())), self.carriers
            )
        self.carriers.setdefault(unit.origin, []).append(unit.action.id)
        self.emitted.append(unit.action)
        for passed in self.passed.values():
            passed.add(unit.origin)

    def _join(self, unit: _Unit, account: str) -> None:
        passed = self.passed.get(account, set())
        if passed and (unit.waits is None or passed & set(unit.waits)):
            self.late.add(account)
        depends = set(self.seen) if unit.waits is None else set(unit.waits)
        if self._close_lanes_holding(depends, account) and account in self.open_lanes:
            self.late.add(account)
        if account not in self.open_lanes:
            self.open_lanes[account] = []
            self.passed[account] = set()
            self.placed_at[account] = len(self.emitted)
            self.emitted.append(None)
        self.open_lanes[account].append(unit)


def _lane_of(units: Sequence[_Unit], lane: _AccountLane) -> LaneAction:
    orders = [unit.order for unit in units if unit.order is not None]
    lane.orders.extend(orders)
    by_origin: dict[ActionID, list[LaneOrder]] = {}
    for unit, order in zip(units, orders, strict=True):
        by_origin.setdefault(unit.origin, []).append(order)
    for unit, order in zip(units, orders, strict=True):
        if unit.waits is not None:
            order.waits_on = list(
                chain.from_iterable(by_origin.get(origin, ()) for origin in unit.waits)
            )
    resting_orders = [order for order in orders if order.kind is LaneKind.RESTING]
    declared = {id(order) for order in resting_orders if order.waits_on}
    _hold_in_booking_order(orders)
    for resting in resting_orders:
        _hold_behind_its_profile(resting, orders)
    for resting in resting_orders:
        _hold_behind_resting(resting, orders, id(resting) not in declared)
    return LaneAction(
        symbol=orders[0].symbol,
        is_exit=any(_closes_exposure(order) for order in orders),
        account=lane.account,
        orders=orders,
        account_orders=lane.orders,
        ledgers=lane.ledgers,
        open_orders_known=lane.open_orders_known,
        unanchored=lane.unanchored,
        retries=lane.retries,
    )


def _closes_exposure(order: LaneOrder) -> bool:
    return (
        order.kind is not LaneKind.ENTRY
        and order.booked.is_exit
        or any(carried.closes_exposure for carried in orders_carried(order.booked))
    )


def _hold_in_booking_order(orders: Sequence[LaneOrder]) -> None:
    for at, order in enumerate(orders):
        for earlier in orders[:at]:
            if _keeps_booking_order(earlier, order):
                order.waits_on.append(earlier)


def _keeps_booking_order(earlier: LaneOrder, later: LaneOrder) -> bool:
    if earlier.kind is LaneKind.CLOSE and earlier.symbol in symbols_of(later):
        return True
    kinds = {earlier.kind, later.kind}
    if earlier.symbol != later.symbol or LaneKind.RESTING in kinds:
        return False
    if LaneKind.ENTRY not in kinds:
        return bool(kinds & {LaneKind.CLOSE, LaneKind.CANCEL})
    if kinds == {LaneKind.ENTRY, LaneKind.CANCEL}:
        cancel, entry = (
            (earlier, later) if earlier.kind is LaneKind.CANCEL else (later, earlier)
        )
        return _cancel_reaches(cancel, entry.booked)
    return False


def _cancel_reaches(cancel: LaneOrder, order: BaseExchangeAction) -> bool:
    booked = cancel.booked
    if not isinstance(booked, CancelOrdersForSymbolAction):
        return False
    if booked.order_tag is not None and booked.order_tag not in _carried_tags(order):
        return False
    if isinstance(order, FuturesMarketOrderAction):
        return order.stop_loss is not None or order.take_profit is not None
    return True


def _hold_behind_its_profile(resting: LaneOrder, orders: Iterable[LaneOrder]) -> None:
    if not resting.follows_all:
        return
    tags = _carried_tags(resting.booked)
    for other in _sharing_symbols(resting, orders):
        if (
            other.index < resting.index
            and other.booked.tag in tags
            and not _depends_on(other, resting)
            and all(awaited is not other for awaited in resting.waits_on)
        ):
            resting.waits_on.append(other)


def _hold_behind_resting(
    resting: LaneOrder, orders: Iterable[LaneOrder], holds_its_profile: bool
) -> None:
    for other in _sharing_symbols(resting, orders):
        follows = _follows(other, resting, holds_its_profile)
        if (_depends_on(other, resting) or follows) and not (
            _depends_on(resting, other)
            or any(awaited is resting for awaited in other.waits_on)
        ):
            other.waits_on.append(resting)


def _sharing_symbols(
    resting: LaneOrder, orders: Iterable[LaneOrder]
) -> list[LaneOrder]:
    symbols = symbols_of(resting)
    return [
        other
        for other in orders
        if other.kind is not LaneKind.RESTING and symbols & symbols_of(other)
    ]


def _follows(other: LaneOrder, resting: LaneOrder, holds_its_profile: bool) -> bool:
    if other.index < resting.index or not other.follows_all:
        return False
    if other.kind is LaneKind.CANCEL:
        return _cancel_reaches(other, resting.booked)
    return (
        holds_its_profile
        and other.booked.tag in _carried_tags(resting.booked)
        and not _closes_the_other_side(other, resting)
    )


def _closes_the_other_side(other: LaneOrder, resting: LaneOrder) -> bool:
    return other.kind is LaneKind.EXIT and all(
        member.side is not other.side
        for member in exits_carried(resting.booked)
        if member.symbol == other.symbol
    )


def _depends_on(order: LaneOrder, awaited: LaneOrder) -> bool:
    return any(current is awaited for current in _awaited(order))


def _awaited(order: LaneOrder) -> Iterator[LaneOrder]:
    stack = list(order.waits_on)
    seen: set[int] = set()
    while stack:
        current = stack.pop()
        if id(current) not in seen:
            seen.add(id(current))
            yield current
            stack.extend(current.waits_on)


def _lane_waits(
    units: Sequence[_Unit],
    carriers: Mapping[ActionID, list[ActionID]],
    previous: ActionID | None,
) -> tuple[ActionID, ...] | None:
    if any(unit.waits is None for unit in units):
        return None
    own = {unit.origin for unit in units}
    outside = [
        origin
        for origin in chain.from_iterable(unit.waits or () for unit in units)
        if origin not in own
    ]
    carried = _carried(outside, carriers)
    return carried if previous is None else (*carried, previous)


def _carried(
    origins: Iterable[ActionID], carriers: Mapping[ActionID, list[ActionID]]
) -> tuple[ActionID, ...]:
    return tuple(
        dict.fromkeys(
            chain.from_iterable(carriers.get(origin, [origin]) for origin in origins)
        )
    )
