import logging
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import replace
from itertools import chain

from robottraderslab._internal import altered, profile_of, without_protections
from robottraderslab_core import Symbol
from robottraderslab_core.engine import (
    AccountProtocol,
    StepCount,
    position_steps,
    report_action_refusal,
    to_quantity,
    to_step_count,
)
from robottraderslab_core.exceptions import (
    ExchangeRecoverableError,
    ExchangeTransientError,
    InsufficientMarginError,
)
from robottraderslab_core.exchanges import (
    ActionResult,
    BaseExchangeAction,
    OrderOutcome,
    VenueFill,
    retry_on_transient,
)
from robottraderslab_core.futures import (
    BatchableOrderAction,
    CancelOrdersForSymbolAction,
    ClosePositionAction,
    FuturesMarketOrderAction,
)

from .lane_order import LaneKind, LaneOrder, Step, sizes_after
from .ledger import Ledger
from .resting import orders_carried, reduce_only_resting, sized_resting

logger = logging.getLogger(__name__)

_REFUSED = "the venue did not accept its reduce-only part"
_UNKNOWN = "the answer to its reduce-only part is unknown"
_ANY_FILL = "anything from nothing to all of it"
_AS_PLACED = "what it was placed for"


async def confirm_position(
    account: AccountProtocol,
    symbol: Symbol,
    ledgers: Mapping[Symbol, Ledger],
    retries: tuple[int, float],
) -> None:
    """Read the venue's position on the symbol once and hold the symbol's ledger to it.

    A read within the count's bounds sets the count to it and confirms it,
    a range left by a fill that could not be read included; one outside them
    leaves the ledger stale. A read the venue refuses after its attempts
    keeps the count and bars every plain exit part of the symbol this
    cycle, its reduce-only parts still sent up to what every outcome of the
    count leaves closable.

    Args:
        account: The account whose position is read.
        symbol: The symbol read; `ledgers` holds its ledger.
        ledgers: The ledger of each symbol of the account.
        retries: The attempts of the read and the base delay of its
            retries, in seconds.
    """
    max_attempts, base_delay = retries
    try:
        positions = await account._read_positions(
            [symbol], max_attempts=max_attempts, base_delay=base_delay
        )
    except ExchangeRecoverableError as error:
        logger.warning(
            "%s: the position could not be read, so the symbol's exits send only "
            "what every outcome leaves closable this cycle: %s",
            symbol,
            error,
        )
        ledgers[symbol].confirm(None)
        return
    ledgers[symbol].confirm(position_steps(positions.get(symbol)))


async def send_call(
    call: Sequence[Step],
    account: AccountProtocol,
    orders: Sequence[LaneOrder],
    ledgers: Mapping[Symbol, Ledger],
    unanchored: Collection[Symbol],
    retries: tuple[int, float],
    accepted: list[OrderOutcome],
) -> None:
    """Send one call of a lane and count each answer on its symbol's ledger.

    Args:
        call: The orders of the call, each with its steps and its reduce-only
            flag, the order the rule chose first.
        account: The account the lane's orders are booked on.
        orders: Every order of the account's lanes in the cycle, read to
            tell whether an exit sized from the ledger is still to send.
        ledgers: The ledger of each symbol of the account.
        unanchored: The symbols whose exits send no plain part.
        retries: The attempts of the call and the base delay of its
            retries, in seconds.
        accepted: Gains each order the venue accepts as soon as it is
            answered, before the answer is counted.
    """
    first = call[0][0]
    if first.kind is LaneKind.CLOSE:
        await _send_close(first, orders, ledgers, retries, accepted)
    elif first.kind is LaneKind.CANCEL:
        await _send_cancel(first, ledgers, retries)
    elif first.kind is LaneKind.RESTING:
        await _send_resting(first, account, ledgers, unanchored, retries, accepted)
    elif first.batch is None:
        order, steps, reduce_only = call[0]
        await _send_alone(
            order, steps, reduce_only, account, orders, ledgers, retries, accepted
        )
    else:
        await _send_batched(call, account, orders, ledgers, retries, accepted)


async def _send_close(
    order: LaneOrder,
    orders: Sequence[LaneOrder],
    ledgers: Mapping[Symbol, Ledger],
    retries: tuple[int, float],
    accepted: list[OrderOutcome],
) -> None:
    order.done = True
    ledger = ledgers[order.symbol]
    close = order.booked
    if not isinstance(close, ClosePositionAction):
        raise TypeError(f"{close} is no close of a position a lane sends")
    result = await _attempt(close, retries)
    unanswered = close.unanswered_order
    if not isinstance(result, ActionResult):
        if isinstance(result, ExchangeTransientError):
            ledger.mark_stale()
        elif unanswered is not None:
            ledger.widen_unanswered(unanswered[0], to_step_count(unanswered[1]))
        return
    accepted.extend(result.orders)
    if not result.orders:
        if unanswered is not None:
            ledger.widen(unanswered[0], to_step_count(unanswered[1]))
        ledger.confirm(0)
    for outcome in result.orders:
        placement = outcome.placement
        fill = (
            await _read_fill(order, outcome, _AS_PLACED)
            if sizes_after(orders, order)
            else None
        )
        executed = placement.quantity if fill is None else fill.quantity
        ledger.move(placement.side, to_step_count(executed))


async def _send_cancel(
    order: LaneOrder, ledgers: Mapping[Symbol, Ledger], retries: tuple[int, float]
) -> None:
    order.done = True
    cancel = order.booked
    result = await _attempt(cancel, retries)
    if isinstance(result, ActionResult) and isinstance(
        cancel, CancelOrdersForSymbolAction
    ):
        ledgers[order.symbol].release(cancel.order_tag)


async def _send_resting(
    order: LaneOrder,
    account: AccountProtocol,
    ledgers: Mapping[Symbol, Ledger],
    unanchored: Collection[Symbol],
    retries: tuple[int, float],
    accepted: list[OrderOutcome],
) -> None:
    order.done = True
    if order.rides:
        action: BaseExchangeAction | None = reduce_only_resting(order.booked)
        counts = {}
    else:
        counts = {symbol: ledgers[symbol].rested_count() for symbol in ledgers}
        action = sized_resting(account, order.booked, ledgers, unanchored)
    if action is None:
        return
    result = await _attempt(action, retries)
    if isinstance(result, ActionResult):
        accepted.extend(result.orders)
    elif not isinstance(result, ExchangeTransientError):
        for symbol, count in counts.items():
            ledgers[symbol].forget_rested_since(count)


async def _attempt(
    action: BaseExchangeAction, retries: tuple[int, float]
) -> ActionResult | ExchangeRecoverableError:
    max_attempts, base_delay = retries
    try:
        return await retry_on_transient(
            action.execute, max_attempts=max_attempts, base_delay=base_delay
        )
    except ExchangeRecoverableError as error:
        if isinstance(error, ExchangeTransientError):
            logger.log(
                logging.WARNING if action.is_entry else logging.ERROR,
                "%s (%s) skipped after %d attempts: %s",
                type(action).__name__,
                profile_of(action) if action.closes_exposure else action.symbol,
                max_attempts,
                error,
            )
        else:
            report_action_refusal(action, error, type(action).__name__)
        return error


async def _send_alone(
    order: LaneOrder,
    steps: StepCount,
    reduce_only: bool,
    account: AccountProtocol,
    orders: Sequence[LaneOrder],
    ledgers: Mapping[Symbol, Ledger],
    retries: tuple[int, float],
    accepted: list[OrderOutcome],
) -> None:
    action = _sent_order(account, order, steps, reduce_only)
    ledger = ledgers[order.symbol]
    if action.denial is not None:
        report_action_refusal(
            action,
            ExchangeRecoverableError(action.denial),
            type(action).__name__,
        )
        _finish_unsent(order, steps, reduce_only, _REFUSED)
        return
    result = await _attempt(action, retries)
    if isinstance(result, ExchangeTransientError):
        ledger.widen_unanswered(order.side, steps)
        _finish_unsent(order, steps, reduce_only, _UNKNOWN)
        return
    if isinstance(result, ExchangeRecoverableError):
        _count_refused(order, steps, reduce_only, ledger, result)
        return
    accepted.extend(result.orders)
    if result.orders:
        _take_off(order, steps)
        await _count_accepted(
            order, steps, reduce_only, result.orders[0], orders, ledger
        )


async def _send_batched(
    call: Sequence[Step],
    account: AccountProtocol,
    orders: Sequence[LaneOrder],
    ledgers: Mapping[Symbol, Ledger],
    retries: tuple[int, float],
    accepted: list[OrderOutcome],
) -> None:
    batch = call[0][0].batch
    if batch is None:
        raise TypeError("a batched call carries the members of a booked batch")
    pieces = [step for step in call if step[0].kind is not LaneKind.RESTING]
    sent = [_sent_order(account, *piece) for piece in pieces]
    riders = [order for order, _, _ in call if order.kind is LaneKind.RESTING]
    for rider in riders:
        rider.done = True
    action = replace(
        batch,
        orders=[*sent, *_rider_orders(riders)],
        symbol=sent[0].symbol,
    )
    result = await _attempt(action, retries)
    if isinstance(result, ActionResult):
        accepted.extend(result.orders)
        await _count_members(pieces, sent, result, orders, ledgers)
        return
    for order, steps, reduce_only in pieces:
        if isinstance(result, ExchangeTransientError):
            ledgers[order.symbol].widen_unanswered(order.side, steps)
            _finish_unsent(order, steps, reduce_only, _UNKNOWN)
        else:
            _count_refused(order, steps, reduce_only, ledgers[order.symbol], result)


async def _count_members(
    pieces: Sequence[Step],
    sent: Sequence[FuturesMarketOrderAction],
    result: ActionResult,
    orders: Sequence[LaneOrder],
    ledgers: Mapping[Symbol, Ledger],
) -> None:
    accepted = {outcome.placement.client_order_id: outcome for outcome in result.orders}
    for (order, steps, _), sent_order in zip(pieces, sent, strict=True):
        if sent_order.client_order_id in accepted:
            _take_off(order, steps)
    for (order, steps, reduce_only), sent_order in zip(pieces, sent, strict=True):
        ledger = ledgers[order.symbol]
        outcome = accepted.get(sent_order.client_order_id)
        if outcome is not None:
            await _count_accepted(order, steps, reduce_only, outcome, orders, ledger)
        elif sent_order.denial is not None:
            _finish_unsent(order, steps, reduce_only, _REFUSED)
        else:
            _count_refused(order, steps, reduce_only, ledger, None)


def _rider_orders(riders: Iterable[LaneOrder]) -> list[BatchableOrderAction]:
    return list(
        chain.from_iterable(
            orders_carried(reduce_only_resting(rider.booked)) for rider in riders
        )
    )


def _sent_order(
    account: AccountProtocol, order: LaneOrder, steps: StepCount, reduce_only: bool
) -> FuturesMarketOrderAction:
    booked = order.booked
    if not isinstance(booked, FuturesMarketOrderAction):
        raise TypeError(f"{booked} is no market order a lane sizes")
    if order.kind is not LaneKind.EXIT:
        return booked
    whole = order.pieces == 0 and steps == to_step_count(booked.quantity)
    if whole and booked.reduce_only == reduce_only:
        return booked
    quantity = to_quantity(steps)
    if order.pieces == 0:
        return altered(booked, reduce_only=reduce_only, quantity=quantity)
    return replace(
        without_protections(booked),
        quantity=quantity,
        reduce_only=reduce_only,
        on_filled=None,
        denial=None
        if reduce_only
        else account._quantity_denial(booked.symbol, quantity, booked.trigger_price),
    )


def _count_refused(
    order: LaneOrder,
    steps: StepCount,
    reduce_only: bool,
    ledger: Ledger,
    error: ExchangeRecoverableError | None,
) -> None:
    if (
        reduce_only
        and order.kind is LaneKind.EXIT
        and not isinstance(error, InsufficientMarginError)
    ):
        ledger.mark_stale()
    _finish_unsent(order, steps, reduce_only, _REFUSED)


def _finish_unsent(
    order: LaneOrder, steps: StepCount, reduce_only: bool, why: str
) -> None:
    order.done = True
    if order.kind is not LaneKind.EXIT or not reduce_only:
        return
    held = order.residual - steps
    if not held:
        return
    if order.capped:
        logger.warning(
            "%s: the exit of %s sends nothing more of %s, since %s",
            order.symbol,
            profile_of(order.booked),
            to_quantity(held),
            why,
        )
    else:
        logger.warning(
            "%s: the exit of %s sends no plain remainder of %s, since %s",
            order.symbol,
            profile_of(order.booked),
            to_quantity(held),
            why,
        )


async def _count_accepted(
    order: LaneOrder,
    steps: StepCount,
    reduce_only: bool,
    outcome: OrderOutcome,
    orders: Sequence[LaneOrder],
    ledger: Ledger,
) -> None:
    if reduce_only and not sizes_after(orders, order):
        ledger.move(order.side, steps)
    else:
        await _count_by_fill(order, steps, outcome, orders, ledger)
    order.done = order.kind is LaneKind.ENTRY or order.residual == 0


def _take_off(order: LaneOrder, steps: StepCount) -> None:
    if order.kind is LaneKind.EXIT:
        order.residual -= steps
        order.pieces += 1


async def _count_by_fill(
    order: LaneOrder,
    steps: StepCount,
    outcome: OrderOutcome,
    orders: Sequence[LaneOrder],
    ledger: Ledger,
) -> None:
    if not sizes_after(orders, order):
        ledger.widen(order.side, steps)
        return
    fill = await _read_fill(order, outcome, _ANY_FILL)
    if fill is None:
        ledger.widen(order.side, steps)
    else:
        ledger.move(order.side, to_step_count(fill.quantity))


async def _read_fill(
    order: LaneOrder, outcome: OrderOutcome, counted: str
) -> VenueFill | None:
    try:
        return await outcome.placed_order.read_fill()
    except ExchangeRecoverableError as error:
        logger.warning(
            "%s: the fill of the order of %s could not be read, so the orders "
            "sized after it count on %s: %s",
            order.symbol,
            profile_of(order.booked),
            counted,
            error,
        )
        return None
