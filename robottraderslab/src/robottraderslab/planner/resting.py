import logging
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import replace

from robottraderslab._internal import (
    altered,
    carried_orders,
    profile_of,
    without_protections,
)
from robottraderslab_core import Symbol
from robottraderslab_core.engine import (
    AccountProtocol,
    StepCount,
    to_quantity,
    to_step_count,
)
from robottraderslab_core.exchanges import BaseExchangeAction, OrderSide
from robottraderslab_core.futures import (
    BatchableOrderAction,
    FuturesLimitOrderAction,
    FuturesMarketOrderAction,
    FuturesOrderBatchAction,
    FuturesOrderModifyAction,
)

from .ledger import Ledger

logger = logging.getLogger(__name__)

_ORDER_ACTIONS = (FuturesLimitOrderAction, FuturesMarketOrderAction)


def exits_carried(action: BaseExchangeAction) -> Iterator[BatchableOrderAction]:
    """Yield each exit the action rests: itself, a batch's members or a modification's replacements."""
    yield from (order for order in orders_carried(action) if order.closes_exposure)


def exit_steps_resting(
    action: BaseExchangeAction, symbol: Symbol, side: OrderSide
) -> StepCount:
    """Return the steps the exits the action rests on `symbol` hold on `side`."""
    return sum(
        to_step_count(order.quantity)
        for order in exits_carried(action)
        if order.symbol == symbol and order.side is side
    )


def fits_whole(
    action: BaseExchangeAction,
    ledgers: Mapping[Symbol, Ledger],
    worst: Mapping[Symbol, Ledger],
) -> bool:
    """Whether every exit the action rests goes whole reduce-only whatever the cycle's market orders are answered.

    The action's limits on one symbol and side are counted together, since
    each holds back part of the position from the next.

    Args:
        action: A resting exit, a batch's resting members or a modification.
        ledgers: The ledger of each symbol, holding the reduce-only limits
            counted as resting.
        worst: The ledger of each symbol with the market orders the exit may
            meet counted at their worst for it, a close leaving nothing: at
            plan time every market order of the cycle, in a lane the orders
            still to send that the exit is sized behind.
    """
    limits: dict[tuple[Symbol, OrderSide], StepCount] = {}
    for order in exits_carried(action):
        ledger = ledgers[order.symbol]
        if ledger.is_unread:
            continue
        steps = to_step_count(order.quantity)
        held_back = limits.get((order.symbol, order.side), 0)
        if steps + held_back > _room(order, worst[order.symbol], ledger):
            return False
        if is_limit(order):
            limits[(order.symbol, order.side)] = held_back + steps
    return True


def is_limit(order: BatchableOrderAction) -> bool:
    """Whether the order rests as a limit, which holds the position back on the venues that lock it; a trigger holds nothing back."""
    return isinstance(order, FuturesLimitOrderAction) and order.trigger_price is None


def orders_carried(action: BaseExchangeAction) -> list[BatchableOrderAction]:
    """Return the orders the action places: itself, a batch's members or a modification's replacements."""
    if isinstance(action, (FuturesOrderBatchAction, FuturesOrderModifyAction)):
        return list(carried_orders(action))
    if isinstance(action, _ORDER_ACTIONS):
        return [action]
    return []


def rest_counted(action: BaseExchangeAction, ledgers: Mapping[Symbol, Ledger]) -> None:
    """Count the reduce-only limits and triggers the action rests on their symbols' ledgers."""
    for order in exits_carried(action):
        steps = to_step_count(order.quantity)
        if is_limit(order):
            ledgers[order.symbol].rest(order.tag, order.side, steps)
        else:
            ledgers[order.symbol].rest_trigger(order.side, steps)


def reduce_only_resting(action: BaseExchangeAction) -> BaseExchangeAction:
    """Return the action with every exit it rests sent reduce-only, its id kept; a modification goes as booked."""
    if isinstance(action, FuturesOrderBatchAction):
        return _with_id(
            replace(action, orders=[_reduce_only(order) for order in action.orders]),
            action,
        )
    if isinstance(action, FuturesOrderModifyAction):
        return action
    if isinstance(action, _ORDER_ACTIONS):
        return _reduce_only(action)
    return action


def sized_resting(
    account: AccountProtocol,
    action: BaseExchangeAction,
    ledgers: Mapping[Symbol, Ledger],
    unanchored: Collection[Symbol],
) -> BaseExchangeAction | None:
    """Size each exit the action rests from its symbol's ledger, as it is sent.

    A reduce-only limit rests within what the position closes less what the
    reduce-only limits resting on its side already hold back; a trigger
    within what the position closes. An exit booked plain on an anchored
    symbol rests its part beyond that as a plain order in the same call when
    the position is known exactly and no read of it failed this cycle; any
    other exit, and any exit while an answer is unknown, is cut there, one
    WARNING each. A stale ledger closes
    nothing, and an unread one leaves each exit whole, reduce-only.

    Args:
        account: The account the action is booked on, whose venue's rules
            judge a plain part's quantity.
        action: A resting exit, a batch's resting members or a modification.
        ledgers: The ledger of each symbol, which counts the reduce-only
            limits rested.
        unanchored: The symbols whose exits send no plain part.

    Returns:
        The action to send; None when nothing of it is left.
    """
    if isinstance(action, FuturesOrderModifyAction):
        return _sized_modification(action, ledgers)
    if isinstance(action, FuturesOrderBatchAction):
        orders = _sized_orders(account, action.orders, ledgers, unanchored)
        if not orders:
            return None
        return _with_id(replace(action, orders=orders, symbol=orders[0].symbol), action)
    if not isinstance(action, _ORDER_ACTIONS):
        return action
    pieces = _sized_orders(account, [action], ledgers, unanchored)
    if len(pieces) < 2:
        return pieces[0] if pieces else None
    return FuturesOrderBatchAction(
        exchange=action.exchange, symbol=action.symbol, orders=pieces
    )


def log_cut(order: BaseExchangeAction, steps: StepCount) -> None:
    """Log what of an exit is cut, when anything is."""
    if steps:
        logger.warning(
            "%s: the exit of %s is cut by %s, since only the rest of it reduces "
            "the position the venue holds",
            order.symbol,
            profile_of(order),
            to_quantity(steps),
        )


def _room(order: BatchableOrderAction, worst: Ledger, ledger: Ledger) -> StepCount:
    held_back = ledger.covered(order.side) if is_limit(order) else 0
    return max(0, worst.closable(order.side) - held_back)


def _reduce_only(order: BatchableOrderAction) -> BatchableOrderAction:
    return altered(order, reduce_only=True) if order.closes_exposure else order


def _with_id[A: BaseExchangeAction](copied: A, action: BaseExchangeAction) -> A:
    copied.id = action.id
    return copied


def _sized_modification(
    action: FuturesOrderModifyAction, ledgers: Mapping[Symbol, Ledger]
) -> FuturesOrderModifyAction | None:
    modifications = []
    for modification in action.modifications:
        order = modification.order
        if not order.closes_exposure:
            modifications.append(modification)
            continue
        kept = _kept_reduce_only(order, ledgers[order.symbol])
        log_cut(order, to_step_count(order.quantity) - kept)
        if kept:
            modifications.append(
                replace(modification, order=_reduce_only_part(order, kept))
            )
    if not modifications:
        return None
    return _with_id(replace(action, modifications=modifications), action)


def _sized_orders(
    account: AccountProtocol,
    orders: Iterable[BatchableOrderAction],
    ledgers: Mapping[Symbol, Ledger],
    unanchored: Collection[Symbol],
) -> list[BatchableOrderAction]:
    sized: list[BatchableOrderAction] = []
    for order in orders:
        if not order.closes_exposure:
            sized.append(order)
        else:
            sized.extend(
                _pieces(
                    account, order, ledgers[order.symbol], order.symbol in unanchored
                )
            )
    return sized


def _pieces(
    account: AccountProtocol, order: BatchableOrderAction, ledger: Ledger, capped: bool
) -> list[BatchableOrderAction]:
    steps = to_step_count(order.quantity)
    kept = _kept_reduce_only(order, ledger)
    beyond = steps - kept
    pieces = [_reduce_only_part(order, kept)] if kept else []
    if not beyond:
        return pieces
    if capped or order.reduce_only or not ledger.is_exact or ledger.read_failed:
        log_cut(order, beyond)
        return pieces
    if not kept:
        return [altered(order, denial=_denial(account, order, order.quantity))]
    return [*pieces, _plain_rest(account, order, beyond)]


def _kept_reduce_only(order: BatchableOrderAction, ledger: Ledger) -> StepCount:
    steps = to_step_count(order.quantity)
    kept = steps if ledger.is_unread else min(steps, _room(order, ledger, ledger))
    if kept and is_limit(order):
        ledger.rest(order.tag, order.side, kept)
    elif kept:
        ledger.rest_trigger(order.side, kept)
    return kept


def _reduce_only_part(
    order: BatchableOrderAction, steps: StepCount
) -> BatchableOrderAction:
    if steps == to_step_count(order.quantity):
        return altered(order, reduce_only=True)
    return altered(order, reduce_only=True, quantity=to_quantity(steps))


def _plain_rest(
    account: AccountProtocol, order: BatchableOrderAction, steps: StepCount
) -> BatchableOrderAction:
    quantity = to_quantity(steps)
    return replace(
        without_protections(order),
        quantity=quantity,
        reduce_only=False,
        on_filled=None,
        denial=_denial(account, order, quantity),
    )


def _denial(
    account: AccountProtocol, order: BatchableOrderAction, quantity: float
) -> str | None:
    price = order.price if isinstance(order, FuturesLimitOrderAction) else None
    return order.denial or account._quantity_denial(
        order.symbol, quantity, price or order.trigger_price
    )
