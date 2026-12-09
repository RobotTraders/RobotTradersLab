import logging
from collections import defaultdict
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from operator import attrgetter

from robottraderslab_core import Symbol
from robottraderslab_core.engine import (
    EXTERNAL_TAG,
    FLATTEN_TAG,
    AccountProtocol,
    AccountRequirement,
    StepCount,
    carries_this_bot,
    on_symbol,
    passes_through_flat,
    position_steps,
    signed_position,
    signed_steps,
    to_quantity,
)
from robottraderslab_core.exchanges import (
    Execution,
    OrderProtocol,
    PositionSnapshot,
    tag_of,
)
from robottraderslab_core.strategies import (
    AccountRequirements,
    AccountSnapshot,
    AccountSnapshots,
    BookKeeper,
)

from .tracked_positions import ATTRIBUTION_REACH

logger = logging.getLogger(__name__)

_CLOSES_OF_THE_ENGINE = frozenset({FLATTEN_TAG, EXTERNAL_TAG})


@dataclass(frozen=True, slots=True)
class _Holdings:
    position: PositionSnapshot | None
    own_orders: tuple[OrderProtocol, ...]
    other_orders: int


async def clean_removed_profiles(
    requirements: AccountRequirements,
    account_snapshots: AccountSnapshots,
    bookkeeper: BookKeeper,
    *,
    sitting_out: Collection[Symbol],
    clean: bool,
    max_attempts: int,
    base_delay: float,
) -> None:
    """A profile removed from a bot's configuration leaves its orders and its
    position on the venue with nothing managing them. The position is closed
    reduce-only at market. A position the bot's own fills do not add up to
    exactly is left standing.

    Args:
        requirements: Account declarations collected in `setup`.
        account_snapshots: The snapshots read for this cycle, whose venue
            reads answer for the whole account.
        sitting_out: A market whose profile this run sits out is configured,
            only refused, so it stays as it stands.
        clean: Off, the cycle names at WARNING what it would
            have cleaned and leaves it.
        max_attempts: Total retry attempts for transient errors, per call.
        base_delay: Base retry delay in seconds (doubled on each retry).
    """
    for requirement in requirements._get_all():
        if not (requirement.positions and requirement.open_orders):
            continue
        snapshot = account_snapshots.of(requirement.account)
        holdings = _holdings_outside(requirement, snapshot, sitting_out)
        for symbol in sorted(holdings):
            await _clean_symbol(
                requirement.account,
                snapshot,
                symbol,
                holdings[symbol],
                bookkeeper,
                clean=clean,
                max_attempts=max_attempts,
                base_delay=base_delay,
            )


def _holdings_outside(
    requirement: AccountRequirement,
    snapshot: AccountSnapshot,
    sitting_out: Collection[Symbol],
) -> dict[Symbol, _Holdings]:
    declared = set(requirement.symbols).union(sitting_out)
    orders: defaultdict[Symbol, list[OrderProtocol]] = defaultdict(list)
    for order in snapshot._account_open_orders():
        if order.symbol not in declared:
            orders[order.symbol].append(order)
    positions = {
        symbol: position
        for symbol, position in snapshot._account_positions().items()
        if symbol not in declared
    }
    return {
        symbol: _holdings_of(positions.get(symbol), orders.get(symbol, []))
        for symbol in positions.keys() | orders.keys()
    }


def _holdings_of(
    position: PositionSnapshot | None, orders: list[OrderProtocol]
) -> _Holdings:
    own = tuple(order for order in orders if carries_this_bot(order.client_order_id))
    return _Holdings(position, own, len(orders) - len(own))


async def _clean_symbol(
    account: AccountProtocol,
    snapshot: AccountSnapshot,
    symbol: Symbol,
    holdings: _Holdings,
    bookkeeper: BookKeeper,
    *,
    clean: bool,
    max_attempts: int,
    base_delay: float,
) -> None:
    position = holdings.position
    held = position_steps(position)
    window_steps = _own_steps_since_flat(snapshot._account_executions(), symbol, held)
    if not holdings.own_orders and window_steps is None:
        return
    explained = position is not None and await _explains(
        account, symbol, held, window_steps, max_attempts, base_delay
    )
    closing = position if explained else None
    _name_what_stays(symbol, holdings, closing)
    if closing is None and not holdings.own_orders:
        return
    order_ids = [order.order_id for order in holdings.own_orders]
    _name_what_is_cleaned(symbol, closing, order_ids, clean)
    if clean:
        _book(account, bookkeeper, symbol, closing, order_ids)


def _own_steps_since_flat(
    executions: Iterable[Execution], symbol: Symbol, held: StepCount
) -> StepCount | None:
    """Return what the bot's fills add up to since its share of the symbol last ended, None when none of them follows that end.

    The venue's position before each fill is what it holds now less the fills
    since. A fill the bot did not place that reaches flat or crosses it ended
    whatever the bot held, and a flatten or an external close the bot did not
    place is read as ending it too, filled in full or not. The bot's own fills
    add up whatever they cross, so a position another party holds past the
    bot's own exit is never the bot's.

    Args:
        held: The signed position the venue holds now, in whole steps.
    """
    fills = sorted(on_symbol(executions, symbol), key=attrgetter("venue_order"))
    venue_steps = held - _net_steps(fills)
    own_steps: StepCount | None = None
    for fill in fills:
        before, venue_steps = venue_steps, venue_steps + signed_steps(fill)
        own_steps = _own_steps_after(fill, own_steps, before, venue_steps)
    return own_steps


def _own_steps_after(
    fill: Execution, own_steps: StepCount | None, before: StepCount, after: StepCount
) -> StepCount | None:
    """The bot's own external close took what no profile of it owned, so it
    adds nothing to what the bot's fills add up to.
    """
    tag = tag_of(fill.client_order_id)
    if not carries_this_bot(fill.client_order_id):
        ends_share = passes_through_flat(before, after) or tag in _CLOSES_OF_THE_ENGINE
        return None if ends_share else own_steps
    counted = 0 if tag == EXTERNAL_TAG else signed_steps(fill)
    return (own_steps or 0) + counted


async def _explains(
    account: AccountProtocol,
    symbol: Symbol,
    held: StepCount,
    window_steps: StepCount | None,
    max_attempts: int,
    base_delay: float,
) -> bool:
    """The candle window reaches back the strategy's longest lookback, which a
    position can outlive.
    """
    if window_steps == held:
        return True
    reach = datetime.now(UTC) - ATTRIBUTION_REACH
    fills = await account._executions_since(
        reach, [symbol], max_attempts=max_attempts, base_delay=base_delay
    )
    return _own_steps_since_flat(fills, symbol, held) == held


def _net_steps(executions: Iterable[Execution]) -> StepCount:
    return sum(signed_steps(execution) for execution in executions)


def _name_what_stays(
    symbol: Symbol, holdings: _Holdings, closing: PositionSnapshot | None
) -> None:
    if holdings.other_orders:
        logger.info(
            f"{symbol}: {holdings.other_orders} open order(s) not placed by this "
            "bot, left in place"
        )
    position = holdings.position
    if position is not None and closing is None:
        logger.warning(
            f"{symbol}: the venue holds {signed_position(position):+g}, which this "
            "bot's own fills do not explain, so the position is left standing"
        )


def _name_what_is_cleaned(
    symbol: Symbol,
    closing: PositionSnapshot | None,
    order_ids: list[str],
    clean: bool,
) -> None:
    template = (
        "closing {} and cancelling"
        if clean
        else "`clean_removed_profiles` is off; it would close {} and cancel"
    )
    logger.warning(
        f"{symbol}: no profile declares it any more, "
        + template.format(_closed_quantity(closing))
        + f" {len(order_ids)} order(s) of this bot: {', '.join(order_ids) or 'none'}"
    )


def _closed_quantity(position: PositionSnapshot | None) -> str:
    if position is None:
        return "no position"
    return f"{to_quantity(position_steps(position)):+g}"


def _book(
    account: AccountProtocol,
    bookkeeper: BookKeeper,
    symbol: Symbol,
    closing: PositionSnapshot | None,
    order_ids: list[str],
) -> None:
    if closing is not None:
        bookkeeper.add(account._close_removed_position(symbol))
    for order_id in order_ids:
        bookkeeper.add(account.cancel_order(symbol, order_id))
