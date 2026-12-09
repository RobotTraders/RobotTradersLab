import functools
import logging
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from robottraderslab._internal import sitting_out_symbols
from robottraderslab.bootstrap import (
    AccountConfig,
    BotConfig,
    LiveConfig,
    SecretsByName,
    expected_bot_file,
    load_secrets,
    load_single_account_with_exchange,
    load_single_exchange,
    load_strategy,
)
from robottraderslab.exceptions import (
    BotCriticalError,
    ExchangeRecoverableError,
    ExchangeTransientError,
    NoOpenPositionError,
)
from robottraderslab.exchanges import FuturesExchangeProtocol, next_client_order_id
from robottraderslab.futures import FuturesAccount
from robottraderslab.strategies import (
    AccountSnapshots,
    PositionTracker,
    StrategyRequirements,
    TrackingId,
    TradingMode,
    TradingSystem,
)
from robottraderslab_core import Symbol
from robottraderslab_core.engine import (
    BASE_DELAY_SECONDS,
    EXTERNAL_TAG,
    FLATTEN_TAG,
    MAX_ATTEMPTS,
    StepCount,
    fetch_account_snapshots,
    name_process,
    next_client_order_id_of_no_bot,
    position_steps,
    run_async,
    to_quantity,
)
from robottraderslab_core.exchanges import (
    OrderProtocol,
    OrderSide,
    PlacedOrder,
    PositionSnapshot,
    retry_on_transient,
)

from .runners import require_live_config, run_alone
from .working_copy import load_running_config, naming_the_copy

logger = logging.getLogger(__name__)

_VENUE_FILL_RETENTION = timedelta(days=90)
_ONLY_PROFILES = "The account of `%s` holds only what its profiles own"
_NOTHING_LEFT = "Nothing left to close of %s, it is already gone: %s"
_RUN_AGAIN = "; run the same `rtlab flatten` command again"
_UNREAD_AFTER_REFUSAL = (
    "Could not close %s and could not read its position again, so it may still "
    "be open: the venue answered %s, the read failed with %s%s"
)


def main(folder: Path, symbol: str | None, external: bool) -> int:
    """Clear the bot's account, of all it carries or of what it never opened.

    Args:
        folder: The bot's folder, whose working copy, when it can be read and is
            valid TOML, or else whose `bot.toml`, names the account in
            `[live.trading_account]`, and whose secrets file holds its key.
        symbol: Single symbol to flatten; every symbol is flattened when omitted.
        external: Close, on every symbol the bot's profiles declare, the
            quantity no profile of that bot owns, leaving every profile's own
            quantity and every open order where they are.

    One instance of a config runs at a time, `rtlab live` included, so no
    cycle of the bot places an order while its account is being cleared. A
    close of all the account carries goes out under an id of no bot with the
    engine's tag `flatten`, and a close of what the bot never opened under the
    bot's own id with the engine's tag `external`.

    Returns:
        1 if the account still carries what the command set out to close;
        0 once the venue is confirmed holding what it should; `EX_TEMPFAIL`
        if another process holds the config's instance lock.

    Raises:
        BotCriticalError: If the working copy the bot holds, or its `bot.toml`
            when it holds no usable copy, declares no bot the engine can run or
            no `[live]` section, or, for an external run, tracks no profile a
            position can be attributed to. The error names the working copy
            when it is the file read.
        ExchangeCriticalError: If the account cannot be loaded.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    running = load_running_config(folder)
    bot_config = running.bot
    with naming_the_copy(running):
        live_config = require_live_config(bot_config)
        secrets_by_name = load_secrets(bot_config.secrets_file)
        return run_alone(
            expected_bot_file(folder),
            lambda: _flatten_named(
                folder, bot_config, live_config, secrets_by_name, symbol, external
            ),
        )


def _flatten_named(
    folder: Path,
    bot_config: BotConfig,
    live_config: LiveConfig,
    secrets_by_name: SecretsByName,
    symbol: str | None,
    external: bool,
) -> int:
    if external:
        name_process(bot_config.name, datetime.now(UTC))
        return run_async(
            _flatten_external(
                folder, bot_config, live_config, secrets_by_name, bot_config.name
            )
        )
    target_symbol = Symbol.create(symbol) if symbol is not None else None
    return run_async(
        _flatten(
            live_config.trading_account,
            secrets_by_name,
            target_symbol,
            bot_config.name,
        )
    )


async def _flatten(
    account_config: AccountConfig,
    secrets_by_name: SecretsByName,
    target_symbol: Symbol | None,
    bot_name: str,
) -> int:
    exchange = await load_single_exchange(account_config, secrets_by_name)
    scope = [target_symbol] if target_symbol is not None else []
    open_orders, open_positions = await _read_open_state(exchange, scope)
    target_symbols = (
        {target_symbol}
        if target_symbol is not None
        else _symbols_with_open_state(open_orders, open_positions)
    )

    if not target_symbols:
        logger.info(
            "The account of `%s` is already flat: nothing to cancel or close", bot_name
        )
        return 0

    for target in sorted(target_symbols):
        await _flatten_symbol(exchange, target, open_positions.get(target))

    return await _verify_flat(exchange, bot_name, target_symbols)


async def _read_open_state(
    exchange: FuturesExchangeProtocol, scope: list[Symbol]
) -> tuple[list[OrderProtocol], dict[Symbol, PositionSnapshot]]:
    open_orders = await retry_on_transient(
        exchange.get_open_orders, scope, with_triggers=True
    )
    open_positions = await retry_on_transient(exchange.get_open_positions, scope)
    return open_orders, open_positions


def _symbols_with_open_state(
    open_orders: list[OrderProtocol], open_positions: dict[Symbol, PositionSnapshot]
) -> set[Symbol]:
    return {order.symbol for order in open_orders} | set(open_positions)


async def _flatten_symbol(
    exchange: FuturesExchangeProtocol, symbol: Symbol, position: PositionSnapshot | None
) -> None:
    try:
        await retry_on_transient(exchange.cancel_orders_for_symbol, symbol)
    except ExchangeTransientError as e:
        logger.error(
            "Could not fully flatten `%s` after its retries: %s%s",
            symbol,
            e,
            _RUN_AGAIN,
        )
        return
    except ExchangeRecoverableError as e:
        logger.error("Could not fully flatten `%s`: %s%s", symbol, e, _RUN_AGAIN)
        return
    logger.info("Cancelled open orders for `%s`", symbol)
    if position is not None:
        await _close_position(exchange, symbol, position)


@dataclass(frozen=True, slots=True)
class _Closing:
    name: str
    symbol: Symbol
    steps: StepCount
    kept_steps: StepCount

    def remains_in(self, venue_position: PositionSnapshot | None) -> bool:
        return (
            venue_position is not None
            and (position_steps(venue_position) - self.kept_steps) * self.steps > 0
        )


async def _close_position(
    exchange: FuturesExchangeProtocol, symbol: Symbol, position: PositionSnapshot
) -> None:
    place_order = _closing_order(
        exchange,
        symbol,
        position.side.closing_side,
        position.quantity,
        reduce_only=True,
        client_order_id=next_client_order_id_of_no_bot(FLATTEN_TAG),
    )
    closing = _Closing(
        name=f"the {position.side} position on `{symbol}`",
        symbol=symbol,
        steps=position_steps(position),
        kept_steps=0,
    )
    if await _send_order(exchange, place_order, closing):
        logger.info(
            "Closed %s position on `%s`, quantity %s",
            position.side,
            symbol,
            position.quantity,
        )


def _closing_order(
    exchange: FuturesExchangeProtocol,
    symbol: Symbol,
    side: OrderSide,
    quantity: float,
    *,
    reduce_only: bool,
    client_order_id: str,
) -> Callable[[], Awaitable[PlacedOrder]]:
    return functools.partial(
        exchange.place_market_order,
        symbol,
        side,
        quantity,
        reduce_only=reduce_only,
        client_order_id=client_order_id,
    )


async def _send_order(
    exchange: FuturesExchangeProtocol,
    place_order: Callable[[], Awaitable[PlacedOrder]],
    closing: _Closing,
    *,
    max_attempts: int = MAX_ATTEMPTS,
    base_delay: float = BASE_DELAY_SECONDS,
) -> bool:
    """Send an order that closes a quantity, retrying a transient failure, and say whether it went through.

    A refusal or a transient failure of the order is logged and never raised.
    A refused order is followed by a read of its symbol's position: a quantity
    already gone is logged at INFO, as a no-position answer is, and a quantity
    still there, a read that fails and a transient failure that outlasts the
    retries at ERROR. A critical error propagates.

    Args:
        exchange: The venue the order goes to, read again after a refusal.
        place_order: Sends the order.
        closing: The quantity the order closes, named in the line of a failure.
        max_attempts: Total attempts for a transient failure, of the order and
            of the read.
        base_delay: Ceiling of the first retry delay in seconds.
    """
    try:
        await retry_on_transient(
            place_order, max_attempts=max_attempts, base_delay=base_delay
        )
    except NoOpenPositionError as e:
        logger.info(_NOTHING_LEFT, closing.name, e)
    except ExchangeTransientError as e:
        logger.error(
            "Could not close %s after its retries, so it may still be open: %s%s",
            closing.name,
            e,
            _RUN_AGAIN,
        )
    except ExchangeRecoverableError as e:
        try:
            venue_position = await _read_position(
                exchange, closing.symbol, max_attempts, base_delay
            )
        except ExchangeRecoverableError as read_error:
            logger.error(_UNREAD_AFTER_REFUSAL, closing.name, e, read_error, _RUN_AGAIN)
        else:
            _report_refusal(closing, e, venue_position)
    else:
        return True
    return False


async def _read_position(
    exchange: FuturesExchangeProtocol,
    symbol: Symbol,
    max_attempts: int,
    base_delay: float,
) -> PositionSnapshot | None:
    open_positions = await retry_on_transient(
        exchange.get_open_positions,
        [symbol],
        max_attempts=max_attempts,
        base_delay=base_delay,
    )
    return open_positions.get(symbol)


def _report_refusal(
    closing: _Closing,
    refusal: ExchangeRecoverableError,
    venue_position: PositionSnapshot | None,
) -> None:
    if closing.remains_in(venue_position):
        logger.error(
            "Could not close %s, it stays open: %s%s",
            closing.name,
            refusal,
            _RUN_AGAIN,
        )
    else:
        logger.info(_NOTHING_LEFT, closing.name, refusal)


async def _verify_flat(
    exchange: FuturesExchangeProtocol, bot_name: str, target_symbols: set[Symbol]
) -> int:
    """A venue whose endpoint takes no symbol answers a scoped read with every
    symbol of the account, so the verdict counts the symbols this run set out
    to flatten and no others.
    """
    open_orders, open_positions = await _read_open_state(exchange, list(target_symbols))
    remaining = _symbols_with_open_state(open_orders, open_positions) & target_symbols
    if remaining:
        logger.error(
            "The account of `%s` is NOT flat: an open order or position remains on %s%s",
            bot_name,
            sorted(remaining),
            _RUN_AGAIN,
        )
        return 1

    logger.info(
        "The account of `%s` is flat on %s: no open order, no open position",
        bot_name,
        ", ".join(str(symbol) for symbol in sorted(target_symbols)),
    )
    return 0


@dataclass(frozen=True, slots=True)
class _Attribution:
    symbol: Symbol
    venue_steps: StepCount
    profiles_steps: StepCount

    @property
    def external_quantity(self) -> float:
        return to_quantity(self.external_steps)

    @property
    def external_steps(self) -> StepCount:
        return self.venue_steps - self.profiles_steps


async def _flatten_external(
    folder: Path,
    bot_config: BotConfig,
    live_config: LiveConfig,
    secrets_by_name: SecretsByName,
    bot_name: str,
) -> int:
    exchange, account = await retry_on_transient(
        load_single_account_with_exchange,
        live_config.trading_account,
        secrets_by_name,
        max_attempts=live_config.retry.max_attempts,
        base_delay=live_config.retry.base_delay_seconds,
    )
    requirements, sitting_out = await _declared_requirements(bot_config, account)
    _report_sitting_out_symbols(sitting_out, folder)
    attributions = await _attribute_positions(requirements, live_config, bot_name)
    _report_clean_symbols(attributions)
    external = [
        attribution for attribution in attributions if attribution.external_steps != 0
    ]
    if not external:
        logger.info(_ONLY_PROFILES, bot_name)
        return 0

    for attribution in external:
        if _crosses_flat(attribution):
            _refuse_crossing_flat(attribution, folder)
            continue
        await _close_external_quantity(exchange, attribution, live_config)

    return await _verify_profiles_alone(exchange, live_config, attributions, bot_name)


async def _attribute_positions(
    requirements: StrategyRequirements, live_config: LiveConfig, bot_name: str
) -> list[_Attribution]:
    """Fold the venue's own fills onto the profiles whose tags they carry, so
    what a fold leaves over on a symbol is what no profile of the bot placed. A
    quantity filled before the oldest fill the venue still reports has no
    profile to reach it.

    Raises:
        BotCriticalError: If the strategy tracks no profile a position can
            be attributed to.
    """
    now = datetime.now(UTC)
    account_snapshots = await fetch_account_snapshots(
        requirements.account,
        executions_since=now - _VENUE_FILL_RETENTION,
        max_attempts=live_config.retry.max_attempts,
        base_delay=live_config.retry.base_delay_seconds,
    )
    requirements.tracker.refresh_all(account_snapshots)
    attributions = _attributions(requirements, account_snapshots)
    if not attributions:
        raise BotCriticalError(
            f"The strategy of `{bot_name}` tracks no profile, so nothing on its "
            "account can be told from what it opened; flatten a symbol or pass "
            "--all instead"
        )
    return attributions


async def _declared_requirements(
    bot_config: BotConfig, account: FuturesAccount
) -> tuple[StrategyRequirements, set[Symbol]]:
    """A strategy's `setup` is where its profiles name the symbols they trade
    and the tag their own orders carry; a symbol whose profile the strategy
    refused when it was built is declared by none of them, and comes beside the
    requirements.
    """
    strategy = load_strategy(
        bot_config.strategy.model_dump(),
        config_file=bot_config.config_file,
        account=account,
        trading_system=TradingSystem(trading_mode=TradingMode.LIVE),
        config_dir=bot_config.config_dir,
    )
    requirements = StrategyRequirements()
    await strategy.setup(requirements)
    return requirements, sitting_out_symbols(strategy)


def _attributions(
    requirements: StrategyRequirements, account_snapshots: AccountSnapshots
) -> list[_Attribution]:
    venue_steps: dict[Symbol, StepCount] = {}
    profiles_steps: dict[Symbol, StepCount] = {}
    for requirement in requirements.tracker._get_all():
        account_snapshot = account_snapshots.of(requirement.account)
        for symbol, tracking_ids in requirement.ids_by_symbol.items():
            venue_steps[symbol] = position_steps(account_snapshot.position(symbol))
            profiles_steps[symbol] = profiles_steps.get(symbol, 0) + _owned_steps(
                requirement.tracker, tracking_ids
            )
    return [
        _Attribution(
            symbol=symbol,
            venue_steps=venue_steps[symbol],
            profiles_steps=profiles_steps[symbol],
        )
        for symbol in sorted(profiles_steps)
    ]


def _owned_steps(
    tracker: PositionTracker, tracking_ids: Iterable[TrackingId]
) -> StepCount:
    return sum(
        position_steps(tracked)
        for tracking_id in tracking_ids
        if (tracked := tracker.get(tracking_id)) is not None
    )


def _report_sitting_out_symbols(sitting_out: Iterable[Symbol], folder: Path) -> None:
    for symbol in sorted(sitting_out):
        logger.error(
            "`%s` sits out the run because one of its profiles was refused, so "
            "this command leaves it and `rtlab flatten %s %s` closes it",
            symbol,
            folder,
            symbol,
        )


def _report_clean_symbols(attributions: Iterable[_Attribution]) -> None:
    for attribution in attributions:
        if attribution.external_steps == 0:
            logger.info(
                "`%s` is clean: the venue holds the %+g its profiles own",
                attribution.symbol,
                to_quantity(attribution.profiles_steps),
            )


async def _close_external_quantity(
    exchange: FuturesExchangeProtocol,
    attribution: _Attribution,
    live_config: LiveConfig,
) -> None:
    external_quantity = attribution.external_quantity
    quantity = abs(external_quantity)
    side = OrderSide.SELL if attribution.external_steps > 0 else OrderSide.BUY
    place_order = _closing_order(
        exchange,
        attribution.symbol,
        side,
        quantity,
        reduce_only=_only_reduces(attribution),
        client_order_id=next_client_order_id(EXTERNAL_TAG),
    )
    if await _send_order(
        exchange,
        place_order,
        _external_closing(attribution),
        max_attempts=live_config.retry.max_attempts,
        base_delay=live_config.retry.base_delay_seconds,
    ):
        logger.info(
            "`%s`: %s %g removes the %+g no profile owns, leaving the %+g they own",
            attribution.symbol,
            side,
            quantity,
            external_quantity,
            to_quantity(attribution.profiles_steps),
        )


def _external_closing(attribution: _Attribution) -> _Closing:
    return _Closing(
        name=(
            f"the {attribution.external_quantity:+g} no profile owns "
            f"on `{attribution.symbol}`"
        ),
        symbol=attribution.symbol,
        steps=attribution.external_steps,
        kept_steps=attribution.profiles_steps,
    )


def _crosses_flat(attribution: _Attribution) -> bool:
    """The venue holds the hand's side, so the order restoring the profiles'
    total would carry the position through flat, and a fill no profile placed
    that takes the netted position through flat clears every profile's record
    (`wiki/position-tracking.md`): the profiles would keep their quantity on
    the venue and lose it in their own account of it.
    """
    return attribution.venue_steps * attribution.profiles_steps < 0


def _refuse_crossing_flat(attribution: _Attribution, bot_folder: Path) -> None:
    logger.error(
        "`%s`: the venue holds %+g against the %+g its profiles own, so removing "
        "the %+g no profile owns would take the position through flat and reset "
        "every profile; flatten the symbol instead with `rtlab flatten %s %s` "
        "and let the bot re-enter",
        attribution.symbol,
        to_quantity(attribution.venue_steps),
        to_quantity(attribution.profiles_steps),
        attribution.external_quantity,
        bot_folder,
        attribution.symbol,
    )


def _only_reduces(attribution: _Attribution) -> bool:
    """A venue clamps a reduce-only order at flat."""
    return attribution.profiles_steps * attribution.venue_steps >= 0 and abs(
        attribution.profiles_steps
    ) < abs(attribution.venue_steps)


async def _verify_profiles_alone(
    exchange: FuturesExchangeProtocol,
    live_config: LiveConfig,
    attributions: Sequence[_Attribution],
    bot_name: str,
) -> int:
    """A venue fills what it can of an order and shows the rest only in the
    position it then reports.
    """
    open_positions = await retry_on_transient(
        exchange.get_open_positions,
        [attribution.symbol for attribution in attributions],
        max_attempts=live_config.retry.max_attempts,
        base_delay=live_config.retry.base_delay_seconds,
    )
    unowned = [
        (attribution, difference)
        for attribution in attributions
        if (
            difference := position_steps(open_positions.get(attribution.symbol))
            - attribution.profiles_steps
        )
        != 0
    ]
    if unowned:
        logger.error(
            "The account of `%s` still holds what no profile owns: %s%s",
            bot_name,
            ", ".join(
                f"{attribution.symbol} {to_quantity(difference):+g}"
                for attribution, difference in unowned
            ),
            _run_again_for(attribution for attribution, _ in unowned),
        )
        return 1

    logger.info(_ONLY_PROFILES, bot_name)
    return 0


def _run_again_for(unowned: Iterable[_Attribution]) -> str:
    """Return the advice to run the command again, empty when every symbol crosses flat.

    The same command refuses a symbol crossing flat again.
    """
    if all(_crosses_flat(attribution) for attribution in unowned):
        return ""
    return _RUN_AGAIN
