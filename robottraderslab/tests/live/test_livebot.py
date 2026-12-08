import asyncio
import json
import logging
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import ANY, AsyncMock, Mock, call, patch

import pandas as pd
import pytest
from live_cycle_helpers import bought as _bought
from live_cycle_helpers import candles as _candles
from live_cycle_helpers import logged_at_or_above as _logged_at_or_above
from live_cycle_helpers import long_position as _long_position
from live_cycle_helpers import messages_at as _messages_at
from live_cycle_helpers import (
    requirements_failing_to_refresh as _requirements_failing_to_refresh,
)
from live_cycle_helpers import short_position as _short_position

from robottraderslab import Symbol, TimeFrame
from robottraderslab.exceptions import (
    BotCriticalError,
    DataError,
    ExchangeCriticalError,
    ExchangeRecoverableError,
    ExchangeTransientError,
    InsufficientMarginError,
    MissingOhlcvDataError,
    ProfileConfigError,
    SymbolNotListedError,
)
from robottraderslab.exchanges import (
    Execution,
    FuturesExchangeProtocol,
    MarginMode,
    MarginSettings,
    OrderFill,
    OrderSide,
    OrderType,
    PlacedOrder,
    PositionSide,
    PositionSnapshot,
    VenueFill,
    client_order_id_carrying,
    next_client_order_id,
    tag_of,
)
from robottraderslab.futures import FuturesAccount
from robottraderslab.live.livebot import LiveBot
from robottraderslab.strategies import (
    AccountSnapshots,
    Balance,
    BookKeeper,
    FillDescriber,
    OHLCVs,
    OrderProtocol,
    Profile,
    ProfileStrategy,
    StrategyProtocol,
    TrackingId,
    TradingMode,
    TradingSystem,
    profile_tag,
)
from robottraderslab.strategies.futures import RiskRatio, SizingRule
from robottraderslab_core.engine import (
    FLATTEN_TAG,
    ReportedOutside,
    carries_this_bot,
    name_process,
)
from robottraderslab_core.exchanges import OHLCVProviderProtocol, TriggerType
from robottraderslab_core.ohlcv import TimeframeSnapshot

HAND_OPENED_AT = datetime(2024, 1, 1, 5, tzinfo=UTC)
HAND_LINE = (
    "BTC/USDT:USDT: +1 of the venue's position was opened by an order this "
    "strategy did not place, on 2024-01-01 05:00 UTC; "
    "`rtlab flatten <bot folder> --external` closes it"
)
HAND_HELD = "BTC/USDT:USDT: +1 of the venue's position is held outside this strategy"
GONE = "BTC/USDT:USDT: the quantity no order of this strategy opened is gone"


@dataclass(frozen=True, slots=True)
class _Profile:
    profile_id: str
    timeframe: TimeFrame


@pytest.fixture(autouse=True)
def candle_boundary_clock():
    with patch("robottraderslab.live.livebot.datetime") as mock_datetime:
        mock_datetime.now.return_value = datetime(2026, 1, 1, tzinfo=UTC)
        yield mock_datetime


@pytest.fixture
def exchange(make_venue: Callable[..., Mock]) -> FuturesExchangeProtocol:
    exchange = make_venue()
    exchange.get_open_positions.return_value = {}
    return exchange


@pytest.fixture
def create_timeframe_snapshot():
    def _create_timeframe_snapshot(symbol: Symbol):
        timestamp = datetime.now()
        ohlcv_df = pd.DataFrame(
            {
                "open": [63309.2],
                "high": [64097.6],
                "low": [60136.7],
                "close": [60790.0],
                "volume": [307622.802],
            },
            index=[timestamp],
        )

        timeframe_df = pd.concat(
            [ohlcv_df],
            axis=1,
            keys=[str(symbol)],
            names=["symbol", "metric"],
        )

        return TimeframeSnapshot(
            timestamp,
            ["1d"],
            {"1d": timeframe_df},
            {"1d": pd.DatetimeIndex([timestamp])},
            {"1d": [0]},
            0,
            {},
        )

    return _create_timeframe_snapshot


@pytest.fixture
def create_strategy_place_market_order(
    account: FuturesAccount, create_timeframe_snapshot
):
    def _create_strategy(symbol: Symbol, on_filled) -> StrategyProtocol:
        class Strategy(StrategyProtocol):
            market_type = "futures"

            def __init__(self):
                self._snapshot = create_timeframe_snapshot(symbol)

            async def setup(self, requirements):
                requirements.ohlcv.add(symbol, "1d")
                requirements.account.add(account, symbols=[symbol], positions=True)

            def generate_trading_signals(self, ohlcvs: OHLCVs) -> None:
                pass

            def book_trading_actions(
                self,
                ohlcvs: OHLCVs,
                _snapshots: AccountSnapshots,
                _timestamp: datetime,
                bookkeeper: BookKeeper,
                _triggered_timeframes: set[TimeFrame],
            ) -> None:
                action = account.long_entry(symbol, 1.0).when_filled(on_filled).build()
                bookkeeper.add(action)

        return Strategy()

    return _create_strategy


def test_calls_setup_before_generate_trading_signals(account):
    symbol = Symbol.create("BTC/USDT:USDT")
    calls: list[str] = []

    async def add_requirements(requirements):
        calls.append("setup")
        requirements.ohlcv.add(symbol, "1d")

    strategy = Mock(spec=StrategyProtocol)
    strategy.setup = AsyncMock(side_effect=add_requirements)
    strategy.generate_trading_signals.side_effect = lambda ohlcvs: calls.append(
        "generate"
    )

    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = pd.DataFrame(
        {
            "open": [100.0],
            "high": [110.0],
            "low": [90.0],
            "close": [105.0],
            "volume": [1000],
        },
        index=[pd.Timestamp("2024-01-01")],
    )
    livebot = LiveBot(strategy, ohlcv_provider)

    asyncio.run(livebot.run())

    assert calls[:2] == ["setup", "generate"]


def test_cycle_logs_the_profile_strategy_once_when_setup_is_retried(caplog):
    symbol = Symbol.create("BTC/USDT:USDT")

    class Strategy(ProfileStrategy[_Profile]):
        market_type = "futures"

        def __init__(self):
            super().__init__(
                account=object(),
                trading_system=TradingSystem(trading_mode=TradingMode.LIVE),
                config_dir=None,
                profiles=[{"profile_id": "alpha", "timeframe": "1d"}],
            )
            self._setup_calls = 0

        async def setup(self, requirements):
            self._setup_calls += 1
            if self._setup_calls == 1:
                raise ExchangeTransientError("502 Bad Gateway")
            requirements.ohlcv.add(symbol, "1d")

        def book_profile_actions(
            self, profile, ohlcvs, account_snapshots, timestamp, bookkeeper
        ):
            pass

    strategy = Strategy()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])
    livebot = LiveBot(strategy, ohlcv_provider, base_delay=0)

    with caplog.at_level(logging.DEBUG):
        asyncio.run(livebot.run())

    assert strategy._setup_calls == 2
    logged = [(record.levelno, record.getMessage()) for record in caplog.records]
    assert logged.count((logging.INFO, "Strategy: 1 profile")) == 1
    assert logged.count((logging.DEBUG, "Strategy slots: per-profile booking")) == 1


def test_calls_on_filled_callbacks(
    account, exchange, create_strategy_place_market_order
):
    symbol = Symbol.create("BTC/USDT:USDT")
    on_filled = AsyncMock()
    strategy = create_strategy_place_market_order(symbol, on_filled)

    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = pd.DataFrame(
        {
            "open": [60790.0],
            "high": [64097.6],
            "low": [60136.7],
            "close": [60790.0],
            "volume": [307622.802],
        },
        index=[pd.Timestamp("2024-01-01")],
    )
    livebot = LiveBot(strategy, ohlcv_provider)

    plugin_fill = VenueFill(
        order_id="my-test-id", symbol=symbol, side=OrderSide.BUY, quantity=4.0
    )
    placed_order = PlacedOrder(
        order_id="my-test-id", get_fill=AsyncMock(return_value=plugin_fill)
    )
    exchange.place_market_order.return_value = placed_order

    asyncio.run(livebot.run())

    on_filled.assert_awaited_once_with(
        placed_order,
        OrderFill(
            order_id="my-test-id",
            symbol=symbol,
            side=OrderSide.BUY,
            quantity=4.0,
            kind="market",
            client_order_id=ANY,
            source="strategy",
        ),
    )


@pytest.mark.parametrize(
    "error",
    [
        ExchangeCriticalError("API down"),
        BotCriticalError("API down"),
    ],
    ids=["exchange_critical", "bot_critical"],
)
def test_with_critical_error_in_action_generation(account, error):
    symbol = Symbol.create("BTC/USDT:USDT")

    async def add_requirements(requirements):
        requirements.ohlcv.add(symbol, "1d")

    strategy = Mock(spec=StrategyProtocol)
    strategy.setup = AsyncMock(side_effect=add_requirements)
    strategy.book_trading_actions.side_effect = error

    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = pd.DataFrame(
        {
            "open": [100.0],
            "high": [110.0],
            "low": [90.0],
            "close": [105.0],
            "volume": [1000],
        },
        index=[pd.Timestamp("2024-01-01")],
    )
    livebot = LiveBot(strategy, ohlcv_provider)

    with pytest.raises(type(error), match="API down"):
        asyncio.run(livebot.run())


@pytest.mark.parametrize(
    "error",
    [
        ExchangeCriticalError("Auth expired"),
        BotCriticalError("Auth expired"),
    ],
    ids=["exchange_critical", "bot_critical"],
)
def test_with_critical_error_in_callback(
    account, exchange, create_strategy_place_market_order, error
):
    symbol = Symbol.create("BTC/USDT:USDT")
    on_filled = AsyncMock(side_effect=error)
    strategy = create_strategy_place_market_order(symbol, on_filled)

    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = pd.DataFrame(
        {
            "open": [60790.0],
            "high": [64097.6],
            "low": [60136.7],
            "close": [60790.0],
            "volume": [307622.802],
        },
        index=[pd.Timestamp("2024-01-01")],
    )
    livebot = LiveBot(strategy, ohlcv_provider)

    order_fill = VenueFill(
        order_id="my-test-id", symbol=symbol, side=OrderSide.BUY, quantity=4.0
    )
    placed_order = PlacedOrder(
        order_id="my-test-id", get_fill=AsyncMock(return_value=order_fill)
    )
    exchange.place_market_order.return_value = placed_order

    with pytest.raises(type(error), match="Auth expired"):
        asyncio.run(livebot.run())


@pytest.mark.parametrize(
    "error",
    [
        ExchangeRecoverableError("Rate limited"),
        RuntimeError("Strategy bug"),
    ],
    ids=["recoverable_error", "generic_error"],
)
def test_non_critical_error_in_action_generation_continues_execution(account, error):
    symbol = Symbol.create("BTC/USDT:USDT")

    async def add_requirements(requirements):
        requirements.ohlcv.add(symbol, "1d")

    strategy = Mock(spec=StrategyProtocol)
    strategy.setup = AsyncMock(side_effect=add_requirements)
    strategy.book_trading_actions.side_effect = error

    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = pd.DataFrame(
        {
            "open": [100.0],
            "high": [110.0],
            "low": [90.0],
            "close": [105.0],
            "volume": [1000],
        },
        index=[pd.Timestamp("2024-01-01")],
    )
    livebot = LiveBot(strategy, ohlcv_provider)

    asyncio.run(livebot.run())


@pytest.mark.parametrize(
    ("error", "reported"),
    [
        (
            ExchangeRecoverableError("Timeout"),
            "Exchange rejected operation in callback",
        ),
        (RuntimeError("Callback bug"), "Internal error in callback"),
        (
            asyncio.CancelledError("Callback cancelled itself"),
            "Internal error in callback",
        ),
    ],
    ids=["recoverable_error", "generic_error", "base_exception"],
)
def test_non_critical_error_in_callback_continues_execution(
    account, exchange, create_strategy_place_market_order, caplog, error, reported
):
    symbol = Symbol.create("BTC/USDT:USDT")
    on_filled = AsyncMock(side_effect=error)
    strategy = create_strategy_place_market_order(symbol, on_filled)

    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = pd.DataFrame(
        {
            "open": [60790.0],
            "high": [64097.6],
            "low": [60136.7],
            "close": [60790.0],
            "volume": [307622.802],
        },
        index=[pd.Timestamp("2024-01-01")],
    )
    livebot = LiveBot(strategy, ohlcv_provider)

    order_fill = VenueFill(
        order_id="my-test-id", symbol=symbol, side=OrderSide.BUY, quantity=4.0
    )
    placed_order = PlacedOrder(
        order_id="my-test-id", get_fill=AsyncMock(return_value=order_fill)
    )
    exchange.place_market_order.return_value = placed_order

    with caplog.at_level(logging.WARNING):
        asyncio.run(livebot.run())

    assert reported in caplog.text


def test_declared_account_state_reaches_the_strategy(account, exchange):
    symbol = Symbol.create("BTC/USDT:USDT")
    position = Mock()
    exchange.get_open_positions.return_value = {symbol: position}
    observed = {}

    class Strategy(StrategyProtocol):
        market_type = "futures"

        async def setup(self, requirements):
            requirements.ohlcv.add(symbol, "1d")
            requirements.account.add(account, symbols=[symbol], positions=True)

        def generate_trading_signals(self, ohlcvs):
            pass

        def book_trading_actions(
            self, ohlcvs, account_snapshots, timestamp, bookkeeper, triggered_timeframes
        ):
            observed["position"] = account_snapshots.of(account).position(symbol)

    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = pd.DataFrame(
        {
            "open": [100.0],
            "high": [110.0],
            "low": [90.0],
            "close": [105.0],
            "volume": [1000],
        },
        index=[pd.Timestamp("2024-01-01")],
    )
    livebot = LiveBot(Strategy(), ohlcv_provider)

    asyncio.run(livebot.run())

    assert observed["position"] is position
    exchange.get_open_positions.assert_awaited_once()


def _hold_a_market_nobody_declares(
    exchange: Mock, symbol: Symbol, rung_id: str
) -> None:
    exchange.get_open_positions.return_value = {symbol: _long_position(symbol, 40.0)}
    rung = Mock(spec=OrderProtocol)
    rung.order_id = "rung-1"
    rung.symbol = symbol
    rung.kind = OrderType.LIMIT
    rung.reduce_only = False
    rung.client_order_id = rung_id
    exchange.get_open_orders.return_value = [rung]
    exchange.get_executions_since.return_value = [
        Execution(
            execution_id="fill-1",
            order_id="order-1",
            symbol=symbol,
            side=OrderSide.BUY,
            price=100.0,
            quantity=40.0,
            timestamp=datetime(2025, 12, 31, tzinfo=UTC),
            client_order_id=rung_id,
        )
    ]


def _removed_profile_cycle(
    account: FuturesAccount,
    exchange: Mock,
    removed: Symbol,
    rung_id: str,
    *,
    reads_executions: bool = True,
) -> tuple[StrategyProtocol, Mock, list[datetime]]:
    declared = Symbol.create("BTC/USDT:USDT")

    class Strategy(StrategyProtocol):
        market_type = "futures"

        async def setup(self, requirements):
            requirements.ohlcv.add(declared, "1d")
            requirements.account.add(
                account,
                symbols=[declared],
                positions=True,
                open_orders=True,
                executions=reads_executions,
            )

        def generate_trading_signals(self, ohlcvs):
            pass

        def book_trading_actions(
            self, ohlcvs, account_snapshots, timestamp, bookkeeper, triggered_timeframes
        ):
            booked.append(timestamp)

    booked: list[datetime] = []
    _hold_a_market_nobody_declares(exchange, removed, rung_id)
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = pd.DataFrame(
        {
            "open": [100.0],
            "high": [110.0],
            "low": [90.0],
            "close": [105.0],
            "volume": [1000],
        },
        index=[pd.Timestamp("2024-01-01")],
    )
    return Strategy(), ohlcv_provider, booked


def test_a_cycle_cleans_the_symbol_of_a_removed_profile(account, exchange):
    removed = Symbol.create("DOGE/USDT:USDT")
    name_process("impulse-kraken", datetime(2026, 10, 22, tzinfo=UTC))
    strategy, ohlcv_provider, booked = _removed_profile_cycle(
        account, exchange, removed, next_client_order_id("1d-alpha")
    )

    asyncio.run(LiveBot(strategy, ohlcv_provider).run())

    closed = exchange.place_market_order.await_args.kwargs
    assert closed["symbol"] == removed
    assert closed["side"] == OrderSide.SELL
    assert closed["quantity"] == 40.0
    assert closed["reduce_only"] is True
    assert carries_this_bot(closed["client_order_id"])
    assert tag_of(closed["client_order_id"]) == "flatten"
    exchange.cancel_order_by_id.assert_awaited_once_with(removed, "rung-1")


def test_a_failed_cleanup_read_does_not_stop_the_strategy_booking(
    account, exchange, caplog
):
    removed = Symbol.create("DOGE/USDT:USDT")
    name_process("impulse-kraken", datetime(2026, 10, 22, tzinfo=UTC))
    strategy, ohlcv_provider, booked = _removed_profile_cycle(
        account,
        exchange,
        removed,
        next_client_order_id("1d-alpha"),
        reads_executions=False,
    )
    exchange.get_executions_since.side_effect = ExchangeRecoverableError("refused")

    asyncio.run(LiveBot(strategy, ohlcv_provider).run())

    assert len(booked) == 1
    assert "Cleanup of removed profiles skipped" in caplog.text


def test_an_unexpected_cleanup_failure_does_not_stop_the_strategy_booking(
    account, exchange, caplog
):
    removed = Symbol.create("DOGE/USDT:USDT")
    name_process("impulse-kraken", datetime(2026, 10, 22, tzinfo=UTC))
    strategy, ohlcv_provider, booked = _removed_profile_cycle(
        account,
        exchange,
        removed,
        next_client_order_id("1d-alpha"),
        reads_executions=False,
    )
    exchange.get_executions_since.side_effect = RuntimeError("broken read")

    asyncio.run(LiveBot(strategy, ohlcv_provider).run())

    assert len(booked) == 1
    assert "Internal error cleaning removed profiles" in caplog.text


def test_a_cycle_with_the_cleanup_off_leaves_the_symbol_alone(account, exchange):
    removed = Symbol.create("DOGE/USDT:USDT")
    name_process("impulse-kraken", datetime(2026, 10, 22, tzinfo=UTC))
    strategy, ohlcv_provider, booked = _removed_profile_cycle(
        account, exchange, removed, next_client_order_id("1d-alpha")
    )

    asyncio.run(LiveBot(strategy, ohlcv_provider, clean_removed_profiles=False).run())

    exchange.place_market_order.assert_not_awaited()
    exchange.cancel_order_by_id.assert_not_awaited()


def test_no_account_reads_without_state_declarations(account, exchange):
    symbol = Symbol.create("BTC/USDT:USDT")

    async def add_requirements(requirements):
        requirements.ohlcv.add(symbol, "1d")

    strategy = Mock(spec=StrategyProtocol)
    strategy.setup = AsyncMock(side_effect=add_requirements)

    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = pd.DataFrame(
        {
            "open": [100.0],
            "high": [110.0],
            "low": [90.0],
            "close": [105.0],
            "volume": [1000],
        },
        index=[pd.Timestamp("2024-01-01")],
    )
    livebot = LiveBot(strategy, ohlcv_provider)

    asyncio.run(livebot.run())

    exchange.get_open_positions.assert_not_awaited()
    exchange.get_open_orders.assert_not_awaited()
    exchange.get_balances.assert_not_awaited()


def test_raises_when_no_ohlcv_requirements(account):
    strategy = Mock(spec=StrategyProtocol)
    strategy.setup = AsyncMock()

    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    livebot = LiveBot(strategy, ohlcv_provider)

    with pytest.raises(BotCriticalError, match="declared no OHLCV requirements"):
        asyncio.run(livebot.run())


@patch("asyncio.sleep", new_callable=AsyncMock)
def test_ohlcv_fetch_with_transient_error_then_success(mock_sleep, account):
    symbol = Symbol.create("BTC/USDT:USDT")

    async def add_requirements(requirements):
        requirements.ohlcv.add(symbol, "1d")

    strategy = Mock(spec=StrategyProtocol)
    strategy.setup = AsyncMock(side_effect=add_requirements)

    valid_df = pd.DataFrame(
        {
            "open": [100.0],
            "high": [110.0],
            "low": [90.0],
            "close": [105.0],
            "volume": [1000],
        },
        index=[pd.Timestamp("2024-01-01")],
    )
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.side_effect = [
        ExchangeTransientError("502 Bad Gateway"),
        valid_df,
    ]
    livebot = LiveBot(strategy, ohlcv_provider)

    asyncio.run(livebot.run())

    assert ohlcv_provider.fetch_ohlcv.call_count == 2
    strategy.generate_trading_signals.assert_called_once()


@pytest.fixture
def create_recording_strategy():
    def _create_recording_strategy(
        symbol: Symbol,
        timeframes: list[TimeFrame],
        observed_bookings: list[tuple[datetime, set[TimeFrame]]],
    ) -> StrategyProtocol:
        class Strategy(StrategyProtocol):
            market_type = "futures"

            async def setup(self, requirements):
                for timeframe in timeframes:
                    requirements.ohlcv.add(symbol, timeframe)

            def generate_trading_signals(self, ohlcvs):
                pass

            def book_trading_actions(
                self, ohlcvs, snapshots, timestamp, bookkeeper, triggered_timeframes
            ):
                observed_bookings.append((timestamp, set(triggered_timeframes)))

        return Strategy()

    return _create_recording_strategy


def test_skips_the_run_off_candle_boundaries(
    create_recording_strategy, candle_boundary_clock
):
    symbol = Symbol.create("BTC/USDT:USDT")
    observed_bookings: list[tuple[datetime, set[TimeFrame]]] = []
    strategy = create_recording_strategy(symbol, ["1d"], observed_bookings)
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    candle_boundary_clock.now.return_value = datetime(2026, 1, 1, 3, 7, tzinfo=UTC)

    livebot = LiveBot(strategy, ohlcv_provider)
    asyncio.run(livebot.run())

    ohlcv_provider.fetch_ohlcv.assert_not_called()
    assert observed_bookings == []


def test_books_only_the_timeframes_on_their_boundary(
    create_recording_strategy, candle_boundary_clock
):
    symbol = Symbol.create("BTC/USDT:USDT")
    observed_bookings: list[tuple[datetime, set[TimeFrame]]] = []
    strategy = create_recording_strategy(symbol, ["5m", "15m"], observed_bookings)
    frames = {
        "5m": _candles(["2026-01-01 08:55", "2026-01-01 09:00"]),
        "15m": _candles(["2026-01-01 08:30", "2026-01-01 08:45"]),
    }
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.side_effect = lambda _, timeframe: frames[timeframe]
    candle_boundary_clock.now.return_value = datetime(2026, 1, 1, 9, 5, 1, tzinfo=UTC)

    livebot = LiveBot(strategy, ohlcv_provider)
    asyncio.run(livebot.run())

    assert observed_bookings == [(pd.Timestamp("2026-01-01 09:05"), {"5m"})]


def test_a_shared_close_books_once_with_both_timeframes(create_recording_strategy):
    symbol = Symbol.create("BTC/USDT:USDT")
    observed_bookings: list[tuple[datetime, set[TimeFrame]]] = []
    strategy = create_recording_strategy(symbol, ["5m", "15m"], observed_bookings)
    frames = {
        "5m": _candles(["2026-01-01 09:45", "2026-01-01 09:50", "2026-01-01 09:55"]),
        "15m": _candles(["2026-01-01 09:30", "2026-01-01 09:45"]),
    }
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.side_effect = lambda _, timeframe: frames[timeframe]

    livebot = LiveBot(strategy, ohlcv_provider)
    asyncio.run(livebot.run())

    assert observed_bookings == [(pd.Timestamp("2026-01-01 10:00"), {"5m", "15m"})]


def test_a_closing_timeframe_whose_candle_was_not_fetched_is_not_booked(
    create_recording_strategy, caplog
):
    symbol = Symbol.create("BTC/USDT:USDT")
    observed_bookings: list[tuple[datetime, set[TimeFrame]]] = []
    strategy = create_recording_strategy(symbol, ["5m", "15m"], observed_bookings)
    frames = {
        "5m": _candles(["2026-01-01 09:45", "2026-01-01 09:50", "2026-01-01 09:55"]),
        "15m": _candles(["2026-01-01 09:15", "2026-01-01 09:30"]),
    }
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.side_effect = lambda _, timeframe: frames[timeframe]

    livebot = LiveBot(strategy, ohlcv_provider)
    with caplog.at_level(logging.WARNING):
        asyncio.run(livebot.run())

    assert observed_bookings == [(pd.Timestamp("2026-01-01 10:00"), {"5m"})]
    assert (
        "No candle closing at 2026-01-01 10:00:00 was fetched for 15m, not booked"
        in caplog.messages
    )


def test_no_booking_when_no_closing_timeframe_reaches_the_newest_close(
    create_recording_strategy, candle_boundary_clock
):
    symbol = Symbol.create("BTC/USDT:USDT")
    observed_bookings: list[tuple[datetime, set[TimeFrame]]] = []
    strategy = create_recording_strategy(symbol, ["5m", "1h"], observed_bookings)
    frames = {
        "5m": _candles(["2026-01-01 09:45", "2026-01-01 09:50"]),
        "1h": _candles(["2026-01-01 08:00", "2026-01-01 09:00"]),
    }
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.side_effect = lambda _, timeframe: frames[timeframe]
    candle_boundary_clock.now.return_value = datetime(2026, 1, 1, 10, 5, 1, tzinfo=UTC)

    livebot = LiveBot(strategy, ohlcv_provider)
    asyncio.run(livebot.run())

    assert observed_bookings == []


def test_notifier_fires_only_after_every_action_of_the_cycle_is_placed(
    account, exchange
):
    symbol = Symbol.create("BTC/USDT:USDT")
    log: list[str] = []

    class Strategy(StrategyProtocol):
        market_type = "futures"

        async def setup(self, requirements):
            requirements.ohlcv.add(symbol, "5m")
            requirements.ohlcv.add(symbol, "15m")
            requirements.account.add(account, symbols=[symbol])

        def generate_trading_signals(self, ohlcvs):
            pass

        def book_trading_actions(
            self, ohlcvs, snapshots, timestamp, bookkeeper, triggered_timeframes
        ):
            bookkeeper.add(account.long_entry(symbol, 1.0).build())
            bookkeeper.add(account.long_entry(symbol, 2.0).build())

    def _place_market_order(**_kwargs):
        log.append("placed")
        order_id = f"order-{len(log)}"
        order_fill = VenueFill(
            order_id=order_id, symbol=symbol, side=OrderSide.BUY, quantity=1.0
        )
        return PlacedOrder(
            order_id=order_id,
            get_fill=AsyncMock(return_value=order_fill),
        )

    exchange.place_market_order = AsyncMock(side_effect=_place_market_order)

    frames = {
        "5m": _candles(["2026-01-01 09:45", "2026-01-01 09:50", "2026-01-01 09:55"]),
        "15m": _candles(["2026-01-01 09:30", "2026-01-01 09:45"]),
    }
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.side_effect = lambda _, timeframe: frames[timeframe]

    fill_notifier = AsyncMock(side_effect=lambda _order: log.append("notified"))
    placement_notifier = AsyncMock(side_effect=lambda _order: log.append("announced"))
    livebot = LiveBot(
        Strategy(),
        ohlcv_provider,
        on_fill=[fill_notifier],
        on_placement=[placement_notifier],
    )

    asyncio.run(livebot.run())

    assert log[:2] == ["placed", "placed"]
    assert sorted(log[2:]) == ["announced", "announced", "notified", "notified"]


@pytest.fixture
def create_entry_fill_strategy(account):
    def _create_entry_fill_strategy(
        symbol: Symbol,
        *,
        describer: FillDescriber | None = None,
        symbols: Iterable[Symbol] = (),
    ) -> StrategyProtocol:
        class Strategy(StrategyProtocol):
            market_type = "futures"

            async def setup(self, requirements):
                requirements.ohlcv.add(symbol, "1d")
                requirements.account.add(
                    account,
                    symbols=symbols,
                    notify_entry_fills=True,
                    describe_fills=describer,
                )

            def generate_trading_signals(self, ohlcvs):
                pass

            def book_trading_actions(
                self, ohlcvs, snapshots, timestamp, bookkeeper, triggered_timeframes
            ):
                pass

        return Strategy()

    return _create_entry_fill_strategy


def _entry_fill(
    symbol: Symbol, timestamp: datetime, *, kind: OrderType = "trigger"
) -> Execution:
    return Execution(
        execution_id="fired-1",
        order_id="fired-1",
        symbol=symbol,
        side=OrderSide.BUY,
        price=95.0,
        quantity=1.0,
        timestamp=timestamp,
        kind=kind,
        client_order_id="fakeprocess99-1-r1",
    )


@pytest.mark.parametrize("kind", ["trigger", "limit"])
def test_entry_fills_of_the_closed_candle_reach_notifiers(
    exchange, create_entry_fill_strategy, caplog, kind
):
    symbol = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since = AsyncMock(
        return_value=[
            _entry_fill(symbol, datetime(2024, 1, 1, 5, tzinfo=UTC), kind=kind)
        ]
    )
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    strategy = create_entry_fill_strategy(
        symbol, describer=lambda fill: f"entry on {fill.symbol}"
    )
    livebot = LiveBot(strategy, ohlcv_provider, on_fill=[notifier])
    with caplog.at_level(logging.INFO):
        asyncio.run(livebot.run())

    notifier.assert_awaited_once()
    notified_order = notifier.await_args.args[0]
    assert notified_order.order_id == "fired-1"
    assert notified_order.kind == kind
    assert notified_order.reason == f"entry on {symbol}"
    assert "fired-1" in caplog.text


def test_resting_limit_fill_is_worth_its_quantity_at_its_price(
    exchange, create_entry_fill_strategy
):
    symbol = Symbol.create("BTC/USDT:USDT")
    fill = replace(
        _entry_fill(symbol, datetime(2024, 1, 1, 5, tzinfo=UTC), kind="limit"),
        price=2.5,
        quantity=4.0,
    )
    exchange.get_executions_since = AsyncMock(return_value=[fill])
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    strategy = create_entry_fill_strategy(symbol)
    livebot = LiveBot(strategy, ohlcv_provider, on_fill=[notifier])
    asyncio.run(livebot.run())

    assert notifier.await_args.args[0].filled_value == 10.0


def test_a_fill_of_no_entry_kind_is_not_notified_as_an_entry(
    exchange, create_entry_fill_strategy
):
    symbol = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since = AsyncMock(
        return_value=[
            _entry_fill(symbol, datetime(2024, 1, 1, 5, tzinfo=UTC), kind="stop-loss")
        ]
    )
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    livebot = LiveBot(
        create_entry_fill_strategy(symbol), ohlcv_provider, on_fill=[notifier]
    )
    asyncio.run(livebot.run())

    notifier.assert_not_awaited()


def test_declared_symbols_scope_the_entry_fill_read(
    exchange, create_entry_fill_strategy
):
    symbol = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since = AsyncMock(return_value=[])
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    strategy = create_entry_fill_strategy(symbol, symbols=[symbol])
    livebot = LiveBot(strategy, ohlcv_provider)

    asyncio.run(livebot.run())

    assert exchange.get_executions_since.await_args.args[1] == [symbol]


def test_entry_fills_outside_the_closed_candle_are_left_alone(
    exchange, create_entry_fill_strategy
):
    symbol = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since = AsyncMock(
        return_value=[_entry_fill(symbol, datetime(2024, 1, 2, 1, tzinfo=UTC))]
    )
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    livebot = LiveBot(
        create_entry_fill_strategy(symbol),
        ohlcv_provider,
        on_fill=[notifier],
    )
    asyncio.run(livebot.run())

    notifier.assert_not_awaited()


def test_entry_fills_are_notified_without_a_reason_when_no_describer_is_declared(
    exchange, create_entry_fill_strategy
):
    symbol = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since = AsyncMock(
        return_value=[_entry_fill(symbol, datetime(2024, 1, 1, 5, tzinfo=UTC))]
    )
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    livebot = LiveBot(
        create_entry_fill_strategy(symbol),
        ohlcv_provider,
        on_fill=[notifier],
    )
    asyncio.run(livebot.run())

    notifier.assert_awaited_once()
    assert notifier.await_args.args[0].reason is None


def test_entry_fills_the_describer_disowns_are_left_alone(
    exchange, create_entry_fill_strategy
):
    symbol = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since = AsyncMock(
        return_value=[_entry_fill(symbol, datetime(2024, 1, 1, 5, tzinfo=UTC))]
    )
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    strategy = create_entry_fill_strategy(symbol, describer=lambda fill: None)
    livebot = LiveBot(strategy, ohlcv_provider, on_fill=[notifier])
    asyncio.run(livebot.run())

    notifier.assert_not_awaited()


def test_rejected_entry_fill_read_warns_and_finishes_the_cycle(
    exchange, create_entry_fill_strategy, caplog
):
    symbol = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since = AsyncMock(
        side_effect=ExchangeRecoverableError("read rejected")
    )
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    livebot = LiveBot(
        create_entry_fill_strategy(symbol),
        ohlcv_provider,
        on_fill=[notifier],
    )
    with caplog.at_level(logging.WARNING):
        asyncio.run(livebot.run())

    assert "Entry fill reconciliation failed" in caplog.text
    notifier.assert_not_awaited()


def test_no_entry_fill_reads_without_the_declaration(exchange, account):
    symbol = Symbol.create("BTC/USDT:USDT")

    async def add_requirements(requirements):
        requirements.ohlcv.add(symbol, "1d")
        requirements.account.add(account, symbols=[symbol], positions=True)

    exchange.get_open_positions.return_value = {}
    exchange.get_executions_since = AsyncMock(return_value=[])
    strategy = Mock(spec=StrategyProtocol)
    strategy.setup = AsyncMock(side_effect=add_requirements)
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    livebot = LiveBot(strategy, ohlcv_provider)
    asyncio.run(livebot.run())

    exchange.get_executions_since.assert_not_awaited()


@patch("asyncio.sleep", new_callable=AsyncMock)
def test_ohlcv_fetch_with_persistent_transient_error(mock_sleep, account, caplog):
    symbol = Symbol.create("BTC/USDT:USDT")

    async def add_requirements(requirements):
        requirements.ohlcv.add(symbol, "1d")

    strategy = Mock(spec=StrategyProtocol)
    strategy.setup = AsyncMock(side_effect=add_requirements)

    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.side_effect = ExchangeTransientError("502 Bad Gateway")
    livebot = LiveBot(strategy, ohlcv_provider)

    asyncio.run(livebot.run())

    strategy.generate_trading_signals.assert_not_called()
    assert "No declared market data could be fetched, skipping cycle" in caplog.text


def test_ohlcv_fetch_with_an_error_a_retry_cannot_fix(account, caplog):
    symbol = Symbol.create("BTC/USDT:USDT")

    async def add_requirements(requirements):
        requirements.ohlcv.add(symbol, "1d")

    strategy = Mock(spec=StrategyProtocol)
    strategy.setup = AsyncMock(side_effect=add_requirements)

    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.side_effect = DataError(
        "BTC/USDT:USDT@1d: failed to fetch from exchange: not listed"
    )
    livebot = LiveBot(strategy, ohlcv_provider)

    asyncio.run(livebot.run())

    strategy.generate_trading_signals.assert_not_called()
    assert ohlcv_provider.fetch_ohlcv.call_count == 1
    assert "No declared market data could be fetched, skipping cycle" in caplog.text


def test_one_failing_symbol_does_not_block_the_others(account, caplog):
    good = Symbol.create("BTC/USDT:USDT")
    bad = Symbol.create("ETH/USDT:USDT")

    async def add_requirements(requirements):
        requirements.ohlcv.add(good, "1d")
        requirements.ohlcv.add(bad, "1d")

    strategy = Mock(spec=StrategyProtocol)
    strategy.setup = AsyncMock(side_effect=add_requirements)

    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)

    def fetch_ohlcv(symbol, timeframe):
        if symbol == bad:
            raise DataError(f"{symbol}@{timeframe}: not listed")
        return _candles(["2024-01-01"])

    ohlcv_provider.fetch_ohlcv.side_effect = fetch_ohlcv
    livebot = LiveBot(strategy, ohlcv_provider)

    asyncio.run(livebot.run())

    strategy.generate_trading_signals.assert_called_once()
    ohlcvs = strategy.generate_trading_signals.call_args.args[0]
    assert len(ohlcvs.column(good, "1d", "close")) == 1
    with pytest.raises(MissingOhlcvDataError):
        ohlcvs.column(bad, "1d", "close")
    assert "skipping this cycle" in caplog.text


def test_a_strategy_error_in_signal_generation_skips_the_cycle(account, caplog):
    symbol = Symbol.create("BTC/USDT:USDT")

    async def add_requirements(requirements):
        requirements.ohlcv.add(symbol, "1d")

    strategy = Mock(spec=StrategyProtocol)
    strategy.setup = AsyncMock(side_effect=add_requirements)
    strategy.generate_trading_signals.side_effect = KeyError("missing column")

    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])
    livebot = LiveBot(strategy, ohlcv_provider)

    asyncio.run(livebot.run())

    strategy.book_trading_actions.assert_not_called()
    assert "Signal generation failed, skipping cycle" in caplog.text


@pytest.mark.parametrize(
    "error",
    [
        ExchangeCriticalError("Signals broke"),
        BotCriticalError("Signals broke"),
    ],
    ids=["exchange_critical", "bot_critical"],
)
def test_with_critical_error_in_signal_generation(account, error):
    symbol = Symbol.create("BTC/USDT:USDT")

    async def add_requirements(requirements):
        requirements.ohlcv.add(symbol, "1d")

    strategy = Mock(spec=StrategyProtocol)
    strategy.setup = AsyncMock(side_effect=add_requirements)
    strategy.generate_trading_signals.side_effect = error

    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])
    livebot = LiveBot(strategy, ohlcv_provider)

    with pytest.raises(type(error), match="Signals broke"):
        asyncio.run(livebot.run())


@pytest.mark.parametrize(
    "error",
    [
        ExchangeCriticalError("Refresh broke"),
        BotCriticalError("Refresh broke"),
    ],
    ids=["exchange_critical", "bot_critical"],
)
def test_with_critical_error_in_tracker_refresh(account, error):
    symbol = Symbol.create("BTC/USDT:USDT")

    async def add_requirements(requirements):
        requirements.ohlcv.add(symbol, "1d")
        requirements.account.add(account, symbols=[symbol])

    strategy = Mock(spec=StrategyProtocol)
    strategy.setup = AsyncMock(side_effect=add_requirements)

    requirements = _requirements_failing_to_refresh(error)

    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])
    livebot = LiveBot(
        strategy, ohlcv_provider, requirements_factory=lambda: requirements
    )

    with pytest.raises(type(error), match="Refresh broke"):
        asyncio.run(livebot.run())


@pytest.fixture
def create_tracking_strategy(account):
    def _create_tracking_strategy(symbol: Symbol) -> StrategyProtocol:
        tracking_id = TrackingId(f"{symbol}@1d#alpha")

        class Strategy(StrategyProtocol):
            market_type = "futures"

            async def setup(self, requirements):
                requirements.ohlcv.add(symbol, "1d")
                requirements.account.add(account, symbols=[symbol])
                requirements.tracker.add(
                    account=account,
                    symbols={tracking_id: symbol},
                    tags={tracking_id: profile_tag("1d", "alpha")},
                )

            def generate_trading_signals(self, ohlcvs):
                pass

            def book_trading_actions(
                self, ohlcvs, snapshots, timestamp, bookkeeper, triggered_timeframes
            ):
                pass

        return Strategy()

    return _create_tracking_strategy


def test_a_fill_outside_the_strategy_is_reported_by_the_cycle_closing_its_candle(
    exchange, create_tracking_strategy, caplog
):
    symbol = Symbol.create("BTC/USDT:USDT")
    _hold_a_position_opened_by_hand(
        exchange, symbol, datetime(2024, 1, 1, 5, tzinfo=UTC)
    )
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(
        ["2023-12-30", "2023-12-31", "2024-01-01"]
    )

    with caplog.at_level(logging.INFO):
        asyncio.run(LiveBot(create_tracking_strategy(symbol), ohlcv_provider).run())

    assert _logged_at_or_above(caplog, logging.WARNING) == [
        "BTC/USDT:USDT: +1 of the venue's position was opened by an order this "
        "strategy did not place, on 2024-01-01 05:00 UTC; "
        "`rtlab flatten <bot folder> --external` closes it"
    ]
    assert _messages_at(caplog, logging.ERROR) == _logged_at_or_above(
        caplog, logging.WARNING
    )


async def test_a_hand_on_the_venue_before_the_closed_candle_is_written_once_then_stated(
    exchange, create_tracking_strategy, report_path, caplog
):
    symbol = Symbol.create("BTC/USDT:USDT")
    _hold_a_position_opened_by_hand(
        exchange, symbol, datetime(2023, 12, 30, 5, tzinfo=UTC)
    )
    strategy = create_tracking_strategy(symbol)

    with caplog.at_level(logging.INFO):
        await _report_cycle(strategy, report_path)
        first_lines = _logged_at_or_above(caplog, logging.WARNING)
        caplog.clear()
        await _report_cycle(strategy, report_path)

    assert first_lines == [
        "BTC/USDT:USDT: +1 of the venue's position was opened by an order this "
        "strategy did not place, on 2023-12-30 05:00 UTC; "
        "`rtlab flatten <bot folder> --external` closes it"
    ]
    assert _logged_at_or_above(caplog, logging.WARNING) == []
    assert HAND_HELD in _messages_at(caplog, logging.INFO)


@pytest.fixture
def create_tracking_strategy_on(
    account: FuturesAccount,
) -> Callable[[list[tuple[Symbol, TimeFrame]]], StrategyProtocol]:
    def _create_tracking_strategy_on(
        series: list[tuple[Symbol, TimeFrame]],
    ) -> StrategyProtocol:
        tracked = Symbol.create("BTC/USDT:USDT")
        tracking_id = TrackingId(f"{tracked}@2h#alpha")

        class Strategy(StrategyProtocol):
            market_type = "futures"

            async def setup(self, requirements):
                for symbol, timeframe in series:
                    requirements.ohlcv.add(symbol, timeframe)
                requirements.account.add(account, symbols=[tracked])
                requirements.tracker.add(
                    account=account,
                    symbols={tracking_id: tracked},
                    tags={tracking_id: profile_tag("2h", "alpha")},
                )

            def generate_trading_signals(self, ohlcvs):
                pass

            def book_trading_actions(
                self, ohlcvs, snapshots, timestamp, bookkeeper, triggered_timeframes
            ):
                pass

        return Strategy()

    return _create_tracking_strategy_on


async def test_a_fill_outside_the_strategy_is_reported_once_across_2h_and_4h(
    exchange, create_tracking_strategy_on, report_path, caplog
):
    symbol = Symbol.create("BTC/USDT:USDT")
    _hold_a_position_opened_by_hand(
        exchange, symbol, datetime(2024, 1, 1, 5, 19, tzinfo=UTC)
    )
    strategy = create_tracking_strategy_on(
        [(symbol, "2h"), (Symbol.create("ETH/USDT:USDT"), "4h")]
    )

    with caplog.at_level(logging.INFO):
        await LiveBot(
            strategy,
            _provider_of(
                {
                    "2h": ["2024-01-01 02:00", "2024-01-01 04:00"],
                    "4h": ["2023-12-31 20:00", "2024-01-01 00:00"],
                }
            ),
            clock=lambda: datetime(2024, 1, 1, 6, 0, 5, tzinfo=UTC),
            reported_file=report_path,
        ).run()
        await LiveBot(
            strategy,
            _provider_of(
                {
                    "2h": ["2024-01-01 04:00", "2024-01-01 06:00"],
                    "4h": ["2024-01-01 00:00", "2024-01-01 04:00"],
                }
            ),
            clock=lambda: datetime(2024, 1, 1, 8, 0, 5, tzinfo=UTC),
            reported_file=report_path,
        ).run()

    assert _logged_at_or_above(caplog, logging.WARNING) == [
        "BTC/USDT:USDT: +1 of the venue's position was opened by an order this "
        "strategy did not place, on 2024-01-01 05:19 UTC; "
        "`rtlab flatten <bot folder> --external` closes it"
    ]
    assert _messages_at(caplog, logging.ERROR) == _logged_at_or_above(
        caplog, logging.WARNING
    )
    assert (
        "BTC/USDT:USDT: +1 of the venue's position is held outside this strategy"
        in _messages_at(caplog, logging.INFO)
    )


async def test_a_fill_outside_the_strategy_is_reported_once_across_3h_and_4h(
    exchange, create_tracking_strategy_on, report_path, caplog
):
    symbol = Symbol.create("BTC/USDT:USDT")
    _hold_a_position_opened_by_hand(
        exchange, symbol, datetime(2024, 1, 1, 2, 30, tzinfo=UTC)
    )
    strategy = create_tracking_strategy_on([(symbol, "3h"), (symbol, "4h")])

    with caplog.at_level(logging.INFO):
        await LiveBot(
            strategy,
            _provider_of(
                {
                    "3h": ["2023-12-31 21:00", "2024-01-01 00:00"],
                    "4h": ["2023-12-31 16:00", "2023-12-31 20:00"],
                }
            ),
            clock=lambda: datetime(2024, 1, 1, 3, 0, 5, tzinfo=UTC),
            reported_file=report_path,
        ).run()
        await LiveBot(
            strategy,
            _provider_of(
                {
                    "3h": ["2023-12-31 21:00", "2024-01-01 00:00"],
                    "4h": ["2023-12-31 20:00", "2024-01-01 00:00"],
                }
            ),
            clock=lambda: datetime(2024, 1, 1, 4, 0, 5, tzinfo=UTC),
            reported_file=report_path,
        ).run()

    assert _logged_at_or_above(caplog, logging.WARNING) == [
        "BTC/USDT:USDT: +1 of the venue's position was opened by an order this "
        "strategy did not place, on 2024-01-01 02:30 UTC; "
        "`rtlab flatten <bot folder> --external` closes it"
    ]


async def test_the_booked_fills_are_read_from_the_earliest_open_of_the_closed_candles(
    account, exchange
):
    tracked = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since.return_value = []

    async def notify(order_fill: OrderFill) -> None:
        pass

    class Strategy(StrategyProtocol):
        market_type = "futures"

        async def setup(self, requirements):
            requirements.ohlcv.add(tracked, "2h")
            requirements.ohlcv.add(Symbol.create("ETH/USDT:USDT"), "4h")
            requirements.account.add(account, symbols=[tracked])

        def generate_trading_signals(self, ohlcvs):
            pass

        def book_trading_actions(
            self, ohlcvs, snapshots, timestamp, bookkeeper, triggered_timeframes
        ):
            bookkeeper.add(account.long_entry(tracked, 1.0).build())

    await LiveBot(
        Strategy(),
        _provider_of(
            {
                "2h": ["2024-01-01 04:00", "2024-01-01 06:00"],
                "4h": ["2024-01-01 00:00", "2024-01-01 04:00"],
            }
        ),
        clock=lambda: datetime(2024, 1, 1, 8, 0, 5, tzinfo=UTC),
        on_fill=[notify],
    ).run()

    assert (
        call(datetime(2024, 1, 1, 4, tzinfo=UTC), [tracked])
        in exchange.get_executions_since.await_args_list
    )


@pytest.fixture
def report_path(tmp_path: Path) -> Path:
    return tmp_path / ".rtlab" / "bot.reported.json"


@pytest.fixture
def hand_held_strategy(
    exchange: Mock, create_tracking_strategy: Callable[[Symbol], StrategyProtocol]
) -> StrategyProtocol:
    symbol = Symbol.create("BTC/USDT:USDT")
    _hold_a_position_opened_by_hand(exchange, symbol, HAND_OPENED_AT)
    return create_tracking_strategy(symbol)


@pytest.fixture
def report_file_seen_at_each_error(report_path: Path) -> Iterator[list[bool]]:
    seen: list[bool] = []
    handler = _RecordingFileAtError(report_path, seen)
    root = logging.getLogger()
    root.addHandler(handler)
    yield seen
    root.removeHandler(handler)


async def test_a_first_cycle_with_nothing_outside_keeps_the_symbol_at_nothing(
    exchange, create_tracking_strategy, account, report_path, caplog
):
    exchange.get_executions_since.return_value = []

    with caplog.at_level(logging.DEBUG):
        await _report_cycle(
            create_tracking_strategy(Symbol.create("BTC/USDT:USDT")), report_path
        )

    assert json.loads(report_path.read_text()) == {
        "version": 1,
        "accounts": {account.name: {"BTC/USDT:USDT": {"steps": 0, "fills": {}}}},
    }
    assert _logged_at_or_above(caplog, logging.WARNING) == []
    assert (
        f"Nothing reported yet of the quantities held outside the strategy at "
        f"`{report_path}`" in _messages_at(caplog, logging.DEBUG)
    )


async def test_a_quantity_outside_with_no_report_file_is_written_at_error_and_kept(
    hand_held_strategy, account, report_path, caplog
):
    with caplog.at_level(logging.INFO):
        await _report_cycle(hand_held_strategy, report_path)

    assert _messages_at(caplog, logging.ERROR) == [HAND_LINE]
    assert json.loads(report_path.read_text()) == _hand_report(account.name)


async def test_a_restart_states_it_at_info_and_writes_nothing(
    hand_held_strategy, report_path
):
    await _report_cycle(hand_held_strategy, report_path)
    written = report_path.stat().st_mtime_ns

    await _report_cycle(hand_held_strategy, report_path)

    assert report_path.stat().st_mtime_ns == written


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        '{"version": 0, "accounts": {}}',
        '{"version": 2, "accounts": {}}',
        '{"version": 1, "accounts": {"Mock": {"BTC/USDT:USDT": {"steps": "a"}}}}',
    ],
    ids=["unreadable", "earlier-version", "later-version", "malformed-entry"],
)
async def test_an_unusable_report_file_reports_again_and_is_rewritten(
    hand_held_strategy, account, report_path, caplog, content
):
    report_path.parent.mkdir()
    report_path.write_text(content)

    with caplog.at_level(logging.INFO):
        await _report_cycle(hand_held_strategy, report_path)

    warnings = _messages_at(caplog, logging.WARNING)
    assert len(warnings) == 1
    assert str(report_path) in warnings[0]
    assert _messages_at(caplog, logging.ERROR) == [HAND_LINE]
    assert json.loads(report_path.read_text()) == _hand_report(account.name)


async def test_a_report_file_that_cannot_be_written_reports_again_next_cycle(
    hand_held_strategy, report_path, caplog
):
    report_path.mkdir(parents=True)

    with caplog.at_level(logging.INFO):
        await _report_cycle(hand_held_strategy, report_path)
        await _report_cycle(hand_held_strategy, report_path)

    errors = _messages_at(caplog, logging.ERROR)
    assert errors.count(HAND_LINE) == 2
    cannot_keep = (
        "Cannot keep what was reported of the quantities held outside the "
        f"strategy `{report_path}`, so the next cycle reports them again: "
    )
    assert sum(error.startswith(cannot_keep) for error in errors) == 2


async def test_the_line_is_written_before_the_report_file(
    hand_held_strategy, report_path, report_file_seen_at_each_error
):
    await _report_cycle(hand_held_strategy, report_path)

    assert report_file_seen_at_each_error == [False]
    assert report_path.exists()


async def test_a_report_of_an_account_no_longer_declared_is_dropped(
    hand_held_strategy, account, report_path, caplog
):
    report_path.parent.mkdir()
    report_path.write_text(
        json.dumps(
            {
                "version": 1,
                "accounts": {
                    "gone": {
                        "ETH/USDT:USDT": {
                            "steps": 5,
                            "fills": {"e9": "2023-12-31T00:00:00+00:00"},
                        }
                    }
                },
            }
        )
    )

    with caplog.at_level(logging.DEBUG):
        await _report_cycle(hand_held_strategy, report_path)

    assert json.loads(report_path.read_text()) == _hand_report(account.name)
    assert (
        "ETH/USDT:USDT on account gone: what was reported of it is dropped, since "
        "the strategy no longer declares it" in _messages_at(caplog, logging.DEBUG)
    )


async def test_each_account_keeps_its_own_report(
    exchange, account, make_live_venue, report_path, caplog
):
    symbol = Symbol.create("BTC/USDT:USDT")
    _hold_a_position_opened_by_hand(exchange, symbol, HAND_OPENED_AT)
    spare_venue = make_live_venue()
    _hold_a_position_opened_by_hand(spare_venue, symbol, HAND_OPENED_AT)
    spare = FuturesAccount(spare_venue, name="spare")
    alpha = TrackingId("BTC/USDT:USDT@1d#alpha")
    beta = TrackingId("BTC/USDT:USDT@1d#beta")

    class Strategy(StrategyProtocol):
        market_type = "futures"

        async def setup(self, requirements):
            requirements.ohlcv.add(symbol, "1d")
            requirements.account.add(account, symbols=[symbol])
            requirements.account.add(spare, symbols=[symbol])
            requirements.tracker.add(
                account=account,
                symbols={alpha: symbol},
                tags={alpha: profile_tag("1d", "alpha")},
            )
            requirements.tracker.add(
                account=spare,
                symbols={beta: symbol},
                tags={beta: profile_tag("1d", "beta")},
            )

        def generate_trading_signals(self, ohlcvs):
            pass

        def book_trading_actions(
            self, ohlcvs, snapshots, timestamp, bookkeeper, triggered_timeframes
        ):
            pass

    with caplog.at_level(logging.INFO):
        await _report_cycle(Strategy(), report_path)

    assert _messages_at(caplog, logging.ERROR) == [HAND_LINE, HAND_LINE]
    assert json.loads(report_path.read_text())["accounts"] == {
        **_hand_report(account.name)["accounts"],
        **_hand_report("spare")["accounts"],
    }


async def test_two_trackers_of_one_account_keep_their_symbols_together(
    exchange, account, report_path, caplog
):
    btc = Symbol.create("BTC/USDT:USDT")
    eth = Symbol.create("ETH/USDT:USDT")
    _hold_a_position_opened_by_hand(exchange, btc, HAND_OPENED_AT)
    exchange.get_open_positions.return_value = {
        **exchange.get_open_positions.return_value,
        eth: _long_position(eth, 2.0),
    }
    exchange.get_executions_since.return_value = [
        *exchange.get_executions_since.return_value,
        Execution(
            execution_id="by-hand-eth",
            order_id="by-hand-eth",
            symbol=eth,
            side=OrderSide.BUY,
            price=100.0,
            quantity=2.0,
            timestamp=HAND_OPENED_AT,
        ),
    ]
    alpha = TrackingId("BTC/USDT:USDT@1d#alpha")
    beta = TrackingId("ETH/USDT:USDT@1d#beta")

    class Strategy(StrategyProtocol):
        market_type = "futures"

        async def setup(self, requirements):
            requirements.ohlcv.add(btc, "1d")
            requirements.account.add(account, symbols=[btc, eth])
            requirements.tracker.add(
                account=account,
                symbols={alpha: btc},
                tags={alpha: profile_tag("1d", "alpha")},
            )
            requirements.tracker.add(
                account=account,
                symbols={beta: eth},
                tags={beta: profile_tag("1d", "beta")},
            )

        def generate_trading_signals(self, ohlcvs):
            pass

        def book_trading_actions(
            self, ohlcvs, snapshots, timestamp, bookkeeper, triggered_timeframes
        ):
            pass

    await _report_cycle(Strategy(), report_path)

    assert json.loads(report_path.read_text())["accounts"][account.name] == {
        "BTC/USDT:USDT": {
            "steps": 100000000,
            "fills": {"by-hand-1": "2024-01-01T05:00:00+00:00"},
        },
        "ETH/USDT:USDT": {
            "steps": 200000000,
            "fills": {"by-hand-eth": "2024-01-01T05:00:00+00:00"},
        },
    }


async def test_a_strategy_tracking_nothing_reads_no_report(
    exchange, create_undeclared_fill_strategy, report_path, caplog
):
    _hold_a_position_opened_by_hand(
        exchange, Symbol.create("BTC/USDT:USDT"), HAND_OPENED_AT
    )

    with caplog.at_level(logging.DEBUG):
        await _report_cycle(
            create_undeclared_fill_strategy(Symbol.create("BTC/USDT:USDT")),
            report_path,
        )

    assert not report_path.exists()
    assert not any("Nothing reported yet" in message for message in caplog.messages)


async def test_a_renamed_account_reports_its_quantity_again(
    hand_held_strategy, account, report_path, caplog
):
    report_path.parent.mkdir()
    report_path.write_text(json.dumps(_hand_report("renamed-away")))

    with caplog.at_level(logging.INFO):
        await _report_cycle(hand_held_strategy, report_path)

    assert _messages_at(caplog, logging.ERROR) == [HAND_LINE]
    assert json.loads(report_path.read_text()) == _hand_report(account.name)


async def test_a_report_file_another_process_holds_open_is_kept_and_reported_again(
    exchange, hand_held_strategy, account, report_path, caplog, monkeypatch
):
    await _report_cycle(hand_held_strategy, report_path)
    _sell_the_hands_quantity_back(exchange)
    caplog.clear()

    def refuse(self: Path, target: Path) -> Path:
        raise PermissionError("held open by another process")

    with caplog.at_level(logging.INFO):
        monkeypatch.setattr(Path, "replace", refuse)
        await _report_cycle(hand_held_strategy, report_path)
        monkeypatch.undo()
        await _report_cycle(hand_held_strategy, report_path)

    assert _messages_at(caplog, logging.WARNING) == [GONE, GONE]
    assert len(_messages_at(caplog, logging.ERROR)) == 1
    assert json.loads(report_path.read_text())["accounts"][account.name] == {
        "BTC/USDT:USDT": {
            "steps": 0,
            "fills": {
                "by-hand-1": "2024-01-01T05:00:00+00:00",
                "by-hand-2": "2024-01-01T06:00:00+00:00",
            },
        }
    }


async def test_a_dry_run_reads_the_reports_and_writes_none(
    exchange, hand_held_strategy, report_path, caplog
):
    await _report_cycle(hand_held_strategy, report_path)
    written = report_path.read_text()
    caplog.clear()

    with caplog.at_level(logging.INFO):
        await _report_cycle(hand_held_strategy, report_path, dry_run=True)
        lines_of_the_dry_run = _logged_at_or_above(caplog, logging.INFO)
        _sell_the_hands_quantity_back(exchange)
        await _report_cycle(hand_held_strategy, report_path, dry_run=True)

    assert HAND_HELD in lines_of_the_dry_run
    assert HAND_LINE not in lines_of_the_dry_run
    assert report_path.read_text() == written


async def test_a_flatten_between_two_cycles_is_reported_gone(
    exchange, hand_held_strategy, account, report_path, caplog
):
    await _report_cycle(hand_held_strategy, report_path)
    _sell_the_hands_quantity_back(
        exchange, client_order_id=client_order_id_carrying(FLATTEN_TAG)
    )
    caplog.clear()

    with caplog.at_level(logging.INFO):
        await _report_cycle(hand_held_strategy, report_path)

    assert _logged_at_or_above(caplog, logging.WARNING) == [GONE]
    assert json.loads(report_path.read_text())["accounts"][account.name] == {
        "BTC/USDT:USDT": {
            "steps": 0,
            "fills": {
                "by-hand-1": "2024-01-01T05:00:00+00:00",
                "by-hand-2": "2024-01-01T06:00:00+00:00",
            },
        }
    }


async def test_a_round_trip_between_two_cycles_is_reported_gone(
    exchange, hand_held_strategy, account, report_path, caplog
):
    report_path.parent.mkdir()
    report_path.write_text(
        json.dumps(
            {
                "version": 1,
                "accounts": {
                    account.name: {"BTC/USDT:USDT": {"steps": 0, "fills": {}}}
                },
            }
        )
    )
    _sell_the_hands_quantity_back(exchange)

    with caplog.at_level(logging.INFO):
        await _report_cycle(hand_held_strategy, report_path)

    assert _logged_at_or_above(caplog, logging.WARNING) == [GONE]
    assert json.loads(report_path.read_text())["accounts"][account.name] == {
        "BTC/USDT:USDT": {
            "steps": 0,
            "fills": {
                "by-hand-1": "2024-01-01T05:00:00+00:00",
                "by-hand-2": "2024-01-01T06:00:00+00:00",
            },
        }
    }


async def test_a_round_trip_read_with_no_report_file_is_kept_without_a_line(
    exchange, hand_held_strategy, account, report_path, caplog
):
    _sell_the_hands_quantity_back(exchange)

    with caplog.at_level(logging.INFO):
        await _report_cycle(hand_held_strategy, report_path)

    assert _logged_at_or_above(caplog, logging.WARNING) == []
    assert json.loads(report_path.read_text())["accounts"][account.name] == {
        "BTC/USDT:USDT": {
            "steps": 0,
            "fills": {
                "by-hand-1": "2024-01-01T05:00:00+00:00",
                "by-hand-2": "2024-01-01T06:00:00+00:00",
            },
        }
    }


async def test_a_bot_with_no_folder_writes_the_line_once_in_one_process(
    hand_held_strategy, caplog
):
    kept_reports: dict[str, dict[str, ReportedOutside]] = {}

    with caplog.at_level(logging.INFO):
        await _report_cycle_kept_in_process(hand_held_strategy, kept_reports)
        first_lines = _logged_at_or_above(caplog, logging.WARNING)
        caplog.clear()
        await _report_cycle_kept_in_process(hand_held_strategy, kept_reports)

    assert first_lines == [HAND_LINE]
    assert _logged_at_or_above(caplog, logging.WARNING) == []
    assert HAND_HELD in _messages_at(caplog, logging.INFO)


async def test_an_opened_line_whose_report_was_lost_is_followed_by_the_gone_line(
    exchange, hand_held_strategy, report_path, caplog
):
    await _report_cycle(hand_held_strategy, report_path)
    report_path.write_text("corrupted after the opened line")
    _sell_the_hands_quantity_back(exchange)
    caplog.clear()

    with caplog.at_level(logging.INFO):
        await _report_cycle(hand_held_strategy, report_path)

    assert _messages_at(caplog, logging.WARNING)[-1] == GONE


async def test_a_dry_run_of_a_bot_with_no_folder_keeps_nothing_for_its_cycle(
    hand_held_strategy, caplog
):
    kept_reports: dict[str, dict[str, ReportedOutside]] = {}
    await _report_cycle_kept_in_process(hand_held_strategy, kept_reports, dry_run=True)
    caplog.clear()

    with caplog.at_level(logging.INFO):
        await _report_cycle_kept_in_process(hand_held_strategy, kept_reports)

    assert _messages_at(caplog, logging.ERROR) == [HAND_LINE]


async def test_an_account_no_longer_declared_leaves_the_reports_kept_in_process(
    hand_held_strategy,
):
    kept_reports: dict[str, dict[str, ReportedOutside]] = {
        "gone": {"ETH/USDT:USDT": ReportedOutside(steps=500000000)}
    }

    await _report_cycle_kept_in_process(hand_held_strategy, kept_reports)

    assert "gone" not in kept_reports


async def test_a_bot_keeping_no_report_writes_no_gone_line_for_a_round_trip(
    exchange, hand_held_strategy, caplog
):
    _sell_the_hands_quantity_back(exchange)
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(
        ["2023-12-30", "2023-12-31", "2024-01-01"]
    )

    with caplog.at_level(logging.INFO):
        await LiveBot(hand_held_strategy, ohlcv_provider).run()

    assert _logged_at_or_above(caplog, logging.WARNING) == []


async def test_a_failed_settlement_writes_no_report(
    exchange, hand_held_strategy, report_path, caplog
):
    hand_fills = exchange.get_executions_since.return_value
    exchange.get_executions_since.side_effect = [
        [],
        ExchangeRecoverableError("the venue refuses the read"),
    ]

    with caplog.at_level(logging.INFO):
        await _report_cycle(hand_held_strategy, report_path)
        reported_by_the_failed_cycle = report_path.exists()
        lines_of_the_failed_cycle = _logged_at_or_above(caplog, logging.ERROR)
        exchange.get_executions_since.side_effect = None
        exchange.get_executions_since.return_value = hand_fills
        caplog.clear()
        await _report_cycle(hand_held_strategy, report_path)

    assert not reported_by_the_failed_cycle
    assert lines_of_the_failed_cycle == [
        "Tracked position settlement failed, skipping cycle: the venue refuses the read"
    ]
    assert _messages_at(caplog, logging.ERROR) == [HAND_LINE]


async def test_a_cycle_ending_before_the_settlement_leaves_the_fill_to_the_next(
    exchange, hand_held_strategy, report_path, caplog
):
    held = exchange.get_open_positions.return_value
    exchange.get_open_positions.side_effect = ExchangeRecoverableError(
        "the venue refuses the read"
    )

    with caplog.at_level(logging.INFO):
        await _report_cycle(hand_held_strategy, report_path)
        lines_of_the_cycle_ending_early = _logged_at_or_above(caplog, logging.ERROR)
        exchange.get_open_positions.side_effect = None
        exchange.get_open_positions.return_value = held
        caplog.clear()
        await _report_cycle(hand_held_strategy, report_path)

    assert lines_of_the_cycle_ending_early == [
        "Account state fetch failed, skipping cycle: the venue refuses the read"
    ]
    assert _messages_at(caplog, logging.ERROR) == [HAND_LINE]


async def test_a_fill_the_venue_publishes_after_the_read_is_written_by_the_next_cycle(
    exchange, hand_held_strategy, report_path, caplog
):
    hand_fills = exchange.get_executions_since.return_value
    exchange.get_executions_since.return_value = []

    with caplog.at_level(logging.INFO):
        await _report_cycle(hand_held_strategy, report_path)
        lines_before_it_is_published = _logged_at_or_above(caplog, logging.WARNING)
        exchange.get_executions_since.return_value = hand_fills
        caplog.clear()
        await _report_cycle(hand_held_strategy, report_path)

    assert lines_before_it_is_published == []
    assert _logged_at_or_above(caplog, logging.WARNING) == [HAND_LINE]


async def test_a_symbol_left_unattributed_keeps_its_report(
    exchange, hand_held_strategy, account, report_path, caplog
):
    report_path.parent.mkdir()
    report_path.write_text(json.dumps(_hand_report(account.name)))
    exchange.get_executions_since.return_value = []

    with caplog.at_level(logging.INFO):
        await _report_cycle(hand_held_strategy, report_path)

    assert _logged_at_or_above(caplog, logging.WARNING) == []
    kept = _hand_report(account.name)
    kept["accounts"][account.name]["BTC/USDT:USDT"]["unattributed"] = True
    assert json.loads(report_path.read_text()) == kept


async def test_an_internal_error_in_the_report_leaves_the_booking_and_the_file(
    account, exchange, report_path, caplog, monkeypatch
):
    symbol = Symbol.create("BTC/USDT:USDT")
    _hold_a_position_opened_by_hand(exchange, symbol, HAND_OPENED_AT)
    tracking_id = TrackingId("BTC/USDT:USDT@1d#alpha")

    class Strategy(StrategyProtocol):
        market_type = "futures"

        async def setup(self, requirements):
            requirements.ohlcv.add(symbol, "1d")
            requirements.account.add(account, symbols=[symbol])
            requirements.tracker.add(
                account=account,
                symbols={tracking_id: symbol},
                tags={tracking_id: profile_tag("1d", "alpha")},
            )

        def generate_trading_signals(self, ohlcvs):
            pass

        def book_trading_actions(
            self, ohlcvs, snapshots, timestamp, bookkeeper, triggered_timeframes
        ):
            bookkeeper.add(account.long_entry(symbol, 1.0).build())

    def break_the_read(self: Path) -> str:
        raise RuntimeError("report broke")

    monkeypatch.setattr(Path, "read_text", break_the_read)

    with caplog.at_level(logging.INFO):
        await _report_cycle(Strategy(), report_path)

    assert (
        "Internal error reporting the quantities held outside the strategy: "
        "report broke" in _messages_at(caplog, logging.ERROR)
    )
    exchange.place_market_order.assert_awaited_once()
    assert not report_path.exists()


def _hold_a_position_opened_by_hand(
    exchange, symbol: Symbol, timestamp: datetime
) -> None:
    exchange.get_open_positions.return_value = {
        symbol: PositionSnapshot(
            symbol=symbol,
            side=PositionSide.LONG,
            quantity=1.0,
            average_entry_price=100.0,
            entry_time=timestamp,
            leverage=1.0,
            liquidation_price=0.0,
            stop_loss_price=None,
            take_profit_price=None,
        )
    }
    exchange.get_executions_since = AsyncMock(
        return_value=[
            Execution(
                execution_id="by-hand-1",
                order_id="by-hand-1",
                symbol=symbol,
                side=OrderSide.BUY,
                price=100.0,
                quantity=1.0,
                timestamp=timestamp,
            )
        ]
    )


@pytest.fixture
def create_venue_fill_strategy(account) -> Callable[..., StrategyProtocol]:
    def _create_venue_fill_strategy(
        symbol: Symbol, *, describer: FillDescriber | None = None
    ) -> StrategyProtocol:
        class Strategy(StrategyProtocol):
            market_type = "futures"

            async def setup(self, requirements):
                requirements.ohlcv.add(symbol, "1d")
                requirements.account.add(
                    account,
                    symbols=[symbol],
                    executions=True,
                    describe_fills=describer,
                )

            def generate_trading_signals(self, ohlcvs):
                pass

            def book_trading_actions(
                self, ohlcvs, snapshots, timestamp, bookkeeper, triggered_timeframes
            ):
                pass

        return Strategy()

    return _create_venue_fill_strategy


@pytest.fixture
def create_undeclared_fill_strategy(account) -> Callable[[Symbol], StrategyProtocol]:
    def _create_undeclared_fill_strategy(symbol: Symbol) -> StrategyProtocol:
        class Strategy(StrategyProtocol):
            market_type = "futures"

            async def setup(self, requirements):
                requirements.ohlcv.add(symbol, "1d")
                requirements.account.add(account, symbols=[symbol])

            def generate_trading_signals(self, ohlcvs):
                pass

            def book_trading_actions(
                self, ohlcvs, snapshots, timestamp, bookkeeper, triggered_timeframes
            ):
                pass

        return Strategy()

    return _create_undeclared_fill_strategy


def _stop_loss_fill(symbol: Symbol, timestamp: datetime) -> Execution:
    return Execution(
        execution_id="sl-1",
        order_id="sl-1",
        symbol=symbol,
        side=OrderSide.SELL,
        price=100.0,
        quantity=1.0,
        timestamp=timestamp,
        kind="stop-loss",
    )


def _take_profit_fill(symbol: Symbol, timestamp: datetime) -> Execution:
    return Execution(
        execution_id="tp-1",
        order_id="tp-1",
        symbol=symbol,
        side=OrderSide.BUY,
        price=100.0,
        quantity=1.0,
        timestamp=timestamp,
        kind="take-profit",
    )


def _liquidation_fill(symbol: Symbol, timestamp: datetime) -> Execution:
    return Execution(
        execution_id="liq-1",
        order_id="liq-1",
        symbol=symbol,
        side=OrderSide.SELL,
        price=100.0,
        quantity=1.0,
        timestamp=timestamp,
        kind="liquidation",
    )


def test_stop_loss_fill_of_the_closed_candle_reaches_notifiers(
    exchange, create_venue_fill_strategy
):
    symbol = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since = AsyncMock(
        return_value=[_stop_loss_fill(symbol, datetime(2024, 1, 1, 5, tzinfo=UTC))]
    )
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    strategy = create_venue_fill_strategy(symbol)
    livebot = LiveBot(strategy, ohlcv_provider, on_fill=[notifier])
    asyncio.run(livebot.run())

    notifier.assert_awaited_once()
    notified_order = notifier.await_args.args[0]
    assert notified_order.order_id == "sl-1"
    assert notified_order.kind == "stop-loss"
    assert notified_order.quantity == 1.0


@pytest.mark.parametrize(
    ("create_fill", "kind"),
    [
        (_stop_loss_fill, "stop-loss"),
        (_take_profit_fill, "take-profit"),
        (_liquidation_fill, "liquidation"),
    ],
    ids=["stop_loss", "take_profit", "liquidation"],
)
def test_venue_fired_fill_is_reported_once_under_an_entry_fill_declaration(
    exchange, create_entry_fill_strategy, create_fill, kind
):
    symbol = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since = AsyncMock(
        return_value=[create_fill(symbol, datetime(2024, 1, 1, 5, tzinfo=UTC))]
    )
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    strategy = create_entry_fill_strategy(symbol, symbols=[symbol])
    livebot = LiveBot(strategy, ohlcv_provider, on_fill=[notifier])
    asyncio.run(livebot.run())

    notifier.assert_awaited_once()
    assert notifier.await_args.args[0].kind == kind


def test_take_profit_fill_of_the_closed_candle_reaches_notifiers(
    exchange, create_venue_fill_strategy
):
    symbol = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since = AsyncMock(
        return_value=[_take_profit_fill(symbol, datetime(2024, 1, 1, 5, tzinfo=UTC))]
    )
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    strategy = create_venue_fill_strategy(symbol)
    livebot = LiveBot(strategy, ohlcv_provider, on_fill=[notifier])
    asyncio.run(livebot.run())

    notifier.assert_awaited_once()
    notified_order = notifier.await_args.args[0]
    assert notified_order.order_id == "tp-1"
    assert notified_order.kind == "take-profit"


def test_liquidation_fill_of_the_closed_candle_reaches_notifiers(
    exchange, create_venue_fill_strategy
):
    symbol = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since = AsyncMock(
        return_value=[_liquidation_fill(symbol, datetime(2024, 1, 1, 5, tzinfo=UTC))]
    )
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    strategy = create_venue_fill_strategy(symbol)
    livebot = LiveBot(strategy, ohlcv_provider, on_fill=[notifier])
    asyncio.run(livebot.run())

    notifier.assert_awaited_once()
    notified_order = notifier.await_args.args[0]
    assert notified_order.order_id == "liq-1"
    assert notified_order.kind == "liquidation"


@pytest.mark.parametrize(
    ("create_fill", "source"),
    [
        (_stop_loss_fill, "stop-loss"),
        (_take_profit_fill, "take-profit"),
        (_liquidation_fill, "liquidation"),
    ],
    ids=["stop_loss", "take_profit", "liquidation"],
)
def test_venue_fired_fill_names_what_fired_it(
    exchange, create_venue_fill_strategy, create_fill, source
):
    symbol = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since = AsyncMock(
        return_value=[create_fill(symbol, datetime(2024, 1, 1, 5, tzinfo=UTC))]
    )
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    strategy = create_venue_fill_strategy(symbol)
    livebot = LiveBot(strategy, ohlcv_provider, on_fill=[notifier])
    asyncio.run(livebot.run())

    assert notifier.await_args.args[0].source == source


def test_venue_fired_fill_carries_the_reason_the_strategy_gives(
    exchange, create_venue_fill_strategy
):
    symbol = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since = AsyncMock(
        return_value=[_take_profit_fill(symbol, datetime(2024, 1, 1, 5, tzinfo=UTC))]
    )
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    strategy = create_venue_fill_strategy(
        symbol, describer=lambda fill: f"exit at reference on {fill.kind}"
    )
    livebot = LiveBot(strategy, ohlcv_provider, on_fill=[notifier])
    asyncio.run(livebot.run())

    assert notifier.await_args.args[0].reason == "exit at reference on take-profit"


def test_venue_fired_fill_carries_the_profit_the_venue_booked(
    exchange, create_venue_fill_strategy
):
    symbol = Symbol.create("BTC/USDT:USDT")
    fill = replace(
        _take_profit_fill(symbol, datetime(2024, 1, 1, 5, tzinfo=UTC)),
        realised_profit=-7.25,
    )
    exchange.get_executions_since = AsyncMock(return_value=[fill])
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    strategy = create_venue_fill_strategy(symbol)
    livebot = LiveBot(strategy, ohlcv_provider, on_fill=[notifier])
    asyncio.run(livebot.run())

    assert notifier.await_args.args[0].realised_profit == -7.25


@pytest.mark.parametrize(
    "create_fill",
    [_stop_loss_fill, _take_profit_fill, _liquidation_fill],
    ids=["stop_loss", "take_profit", "liquidation"],
)
def test_venue_fired_fill_is_worth_its_quantity_at_its_price(
    exchange, create_venue_fill_strategy, create_fill
):
    symbol = Symbol.create("BTC/USDT:USDT")
    fill = replace(
        create_fill(symbol, datetime(2024, 1, 1, 5, tzinfo=UTC)),
        price=2.5,
        quantity=4.0,
    )
    exchange.get_executions_since = AsyncMock(return_value=[fill])
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    strategy = create_venue_fill_strategy(symbol)
    livebot = LiveBot(strategy, ohlcv_provider, on_fill=[notifier])
    asyncio.run(livebot.run())

    assert notifier.await_args.args[0].filled_value == 10.0


def test_venue_fired_fill_states_what_it_did_to_the_position(
    exchange, create_venue_fill_strategy
):
    symbol = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since = AsyncMock(
        return_value=[_stop_loss_fill(symbol, datetime(2024, 1, 1, 5, tzinfo=UTC))]
    )
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    strategy = create_venue_fill_strategy(symbol)
    livebot = LiveBot(strategy, ohlcv_provider, on_fill=[notifier])
    asyncio.run(livebot.run())

    assert notifier.await_args.args[0].effect == "close"


def test_stop_loss_fill_outside_the_closed_candle_is_left_alone(
    exchange, create_venue_fill_strategy
):
    symbol = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since = AsyncMock(
        return_value=[_stop_loss_fill(symbol, datetime(2024, 1, 2, 1, tzinfo=UTC))]
    )
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    strategy = create_venue_fill_strategy(symbol)
    livebot = LiveBot(strategy, ohlcv_provider, on_fill=[notifier])
    asyncio.run(livebot.run())

    notifier.assert_not_awaited()


def test_no_tp_sl_fetch_without_the_declaration(exchange, account):
    symbol = Symbol.create("BTC/USDT:USDT")

    async def add_requirements(requirements):
        requirements.ohlcv.add(symbol, "1d")
        requirements.account.add(account, symbols=[symbol], positions=True)

    exchange.get_open_positions.return_value = {}
    exchange.get_executions_since = AsyncMock(return_value=[])
    strategy = Mock(spec=StrategyProtocol)
    strategy.setup = AsyncMock(side_effect=add_requirements)
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    livebot = LiveBot(strategy, ohlcv_provider)
    asyncio.run(livebot.run())

    exchange.get_executions_since.assert_not_awaited()


def test_stop_loss_fill_reaches_a_subscriber_the_strategy_never_declared(
    exchange, create_undeclared_fill_strategy
):
    symbol = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since = AsyncMock(
        return_value=[_stop_loss_fill(symbol, datetime(2024, 1, 1, 5, tzinfo=UTC))]
    )
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    strategy = create_undeclared_fill_strategy(symbol)
    livebot = LiveBot(strategy, ohlcv_provider, on_fill=[notifier])
    asyncio.run(livebot.run())

    notifier.assert_awaited_once()
    assert notifier.await_args.args[0].order_id == "sl-1"


def test_no_venue_fired_fetch_without_a_subscriber_or_a_declaration(
    exchange, create_undeclared_fill_strategy
):
    symbol = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since = AsyncMock(return_value=[])
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    strategy = create_undeclared_fill_strategy(symbol)
    livebot = LiveBot(strategy, ohlcv_provider)
    asyncio.run(livebot.run())

    exchange.get_executions_since.assert_not_awaited()


def test_an_entry_fill_seen_by_two_consecutive_cycles_is_reported_once(
    exchange, create_entry_fill_strategy
):
    symbol = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since = AsyncMock(
        return_value=[_entry_fill(symbol, datetime(2024, 1, 1, 5, tzinfo=UTC))]
    )
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.side_effect = [
        _candles(["2024-01-01"]),
        _candles(["2024-01-01", "2024-01-02"]),
    ]

    strategy = create_entry_fill_strategy(symbol)
    livebot = LiveBot(strategy, ohlcv_provider, on_fill=[notifier])
    asyncio.run(livebot.run())
    asyncio.run(livebot.run())

    notifier.assert_awaited_once()


def test_a_fill_seen_by_two_consecutive_cycles_is_reported_once(
    exchange, create_venue_fill_strategy
):
    symbol = Symbol.create("BTC/USDT:USDT")
    fill = _stop_loss_fill(symbol, datetime(2024, 1, 1, 5, tzinfo=UTC))
    exchange.get_executions_since = AsyncMock(return_value=[fill])
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.side_effect = [
        _candles(["2024-01-01"]),
        _candles(["2024-01-01", "2024-01-02"]),
    ]

    strategy = create_venue_fill_strategy(symbol)
    livebot = LiveBot(strategy, ohlcv_provider, on_fill=[notifier])
    asyncio.run(livebot.run())
    asyncio.run(livebot.run())

    notifier.assert_awaited_once()


def test_entry_fill_states_what_the_strategy_did_to_the_position(
    exchange, create_entry_fill_strategy
):
    symbol = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since = AsyncMock(
        return_value=[_entry_fill(symbol, datetime(2024, 1, 1, 5, tzinfo=UTC))]
    )
    exchange.get_open_positions.return_value = {symbol: _long_position(symbol, 1.0)}
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    strategy = create_entry_fill_strategy(symbol, symbols=[symbol])
    livebot = LiveBot(strategy, ohlcv_provider, on_fill=[notifier])
    asyncio.run(livebot.run())

    notified_order = notifier.await_args.args[0]
    assert notified_order.effect == "open"
    assert notified_order.source == "strategy"


def test_entry_fill_with_no_stream_to_attribute_it_against(
    exchange, create_entry_fill_strategy
):
    symbol = Symbol.create("BTC/USDT:USDT")
    exchange.get_executions_since = AsyncMock(
        return_value=[_entry_fill(symbol, datetime(2024, 1, 1, 5, tzinfo=UTC))]
    )
    notifier = AsyncMock()
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])

    strategy = create_entry_fill_strategy(symbol)
    livebot = LiveBot(strategy, ohlcv_provider, on_fill=[notifier])
    asyncio.run(livebot.run())

    notified_order = notifier.await_args.args[0]
    assert notified_order.effect is None
    assert notified_order.source == "strategy"


DOGE = Symbol.create("DOGE/USDT:USDT")
TAKE_PROFIT = 0.25
TAKE_PROFIT_ORDER = PlacedOrder(order_id="tp-1")


def _resting_order(symbol: Symbol, kind: str, order_id: str) -> Mock:
    order = Mock(spec=OrderProtocol)
    order.symbol = symbol
    order.kind = kind
    order.order_id = order_id
    return order


@pytest.fixture
def create_protection_strategy(
    account: FuturesAccount, create_booking_strategy: Callable[..., StrategyProtocol]
) -> Callable[[Symbol, float], StrategyProtocol]:
    def _create_protection_strategy(
        symbol: Symbol, take_profit: float
    ) -> StrategyProtocol:
        return create_booking_strategy(
            symbol,
            [symbol],
            lambda bookkeeper: bookkeeper.add(
                account.move_take_profit(symbol, take_profit)
            ),
        )

    return _create_protection_strategy


@pytest.fixture
def protection_livebot(exchange, create_protection_strategy) -> LiveBot:
    exchange.update_position_take_profit.return_value = TAKE_PROFIT_ORDER
    exchange.get_open_orders.return_value = [
        _resting_order(DOGE, "take-profit", TAKE_PROFIT_ORDER.order_id)
    ]
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])
    return LiveBot(create_protection_strategy(DOGE, TAKE_PROFIT), ohlcv_provider)


def test_a_protection_the_venue_rejects_once_rests_at_the_booked_level_when_the_cycle_ends(
    exchange, protection_livebot
):
    exchange.update_position_take_profit.side_effect = [
        ExchangeRecoverableError("code 99999"),
        TAKE_PROFIT_ORDER,
    ]

    asyncio.run(protection_livebot.run())

    assert exchange.update_position_take_profit.await_count == 2
    exchange.update_position_take_profit.assert_awaited_with(
        DOGE, TAKE_PROFIT, TriggerType.DEFAULT, ANY
    )


def test_a_protection_the_venue_rejects_twice_names_the_symbol_the_protection_and_the_level(
    exchange, protection_livebot, caplog
):
    exchange.update_position_take_profit.side_effect = ExchangeRecoverableError(
        "code 99999"
    )

    with caplog.at_level(logging.WARNING):
        asyncio.run(protection_livebot.run())

    [record] = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert "DOGE/USDT:USDT" in record.message
    assert "take-profit" in record.message
    assert "0.25" in record.message


def test_a_cycle_whose_protections_all_rest_as_booked(
    exchange, protection_livebot, caplog
):
    with caplog.at_level(logging.WARNING):
        asyncio.run(protection_livebot.run())

    exchange.update_position_take_profit.assert_awaited_once_with(
        DOGE, TAKE_PROFIT, TriggerType.DEFAULT, ANY
    )
    sent_id = exchange.update_position_take_profit.await_args.args[3]
    assert tag_of(sent_id) == "tp"
    assert caplog.records == []


def test_a_cycle_booking_protections_reads_the_venue_back_once_after_its_actions_ran(
    exchange, protection_livebot
):
    asyncio.run(protection_livebot.run())

    exchange.get_open_orders.assert_awaited_once_with([DOGE])
    call_names = [name for name, _args, _kwargs in exchange.mock_calls]
    assert call_names.index("update_position_take_profit") < call_names.index(
        "get_open_orders"
    )


def test_a_cycle_booking_no_protection_reads_nothing_back(account, exchange):
    async def add_requirements(requirements):
        requirements.ohlcv.add(DOGE, "1d")
        requirements.account.add(account, symbols=[DOGE], positions=True)

    strategy = Mock(spec=StrategyProtocol)
    strategy.setup = AsyncMock(side_effect=add_requirements)
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])
    livebot = LiveBot(strategy, ohlcv_provider)

    asyncio.run(livebot.run())

    exchange.get_open_orders.assert_not_awaited()


def test_a_protection_the_venue_holds_under_another_id_is_re_issued_and_read_back(
    exchange, protection_livebot
):
    exchange.get_open_orders.side_effect = [
        [_resting_order(DOGE, "take-profit", "tp-old")],
        [_resting_order(DOGE, "take-profit", TAKE_PROFIT_ORDER.order_id)],
    ]

    asyncio.run(protection_livebot.run())

    assert exchange.update_position_take_profit.await_count == 2
    assert exchange.get_open_orders.await_count == 2


def test_a_protection_absent_after_the_re_issue_names_the_symbol_the_protection_and_the_level(
    exchange, protection_livebot, caplog
):
    exchange.get_open_orders.return_value = []

    with caplog.at_level(logging.WARNING):
        asyncio.run(protection_livebot.run())

    [record] = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert "DOGE/USDT:USDT" in record.message
    assert "take-profit" in record.message
    assert "0.25" in record.message


ISOLATED_5X = MarginSettings(leverage=5.0, margin_mode=MarginMode.ISOLATED)


@pytest.fixture
def create_margin_target_livebot(
    account: FuturesAccount, exchange: Mock
) -> Callable[[list[str], float], LiveBot]:
    def _create(events: list[str], held_leverage: float) -> LiveBot:
        exchange.get_margin_settings.return_value = {
            DOGE: MarginSettings(
                leverage=held_leverage, margin_mode=MarginMode.ISOLATED
            )
        }
        exchange.set_leverage.side_effect = lambda *_: events.append("set_leverage")

        class Strategy(StrategyProtocol):
            market_type = "futures"

            async def setup(self, requirements):
                requirements.ohlcv.add(DOGE, "1d")
                requirements.account.add(account, margin_targets={DOGE: ISOLATED_5X})

            def generate_trading_signals(self, ohlcvs):
                pass

            def book_trading_actions(
                self, ohlcvs, account_snapshots, timestamp, bookkeeper, timeframes
            ):
                leverage = account_snapshots.of(account).margin_settings(DOGE).leverage
                events.append(f"book at {leverage}")
                bookkeeper.add(account.long_entry(DOGE, 1.0))

        ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
        ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])
        return LiveBot(Strategy(), ohlcv_provider)

    return _create


def test_a_declared_leverage_is_set_before_the_strategy_books(
    create_margin_target_livebot,
):
    events: list[str] = []

    asyncio.run(create_margin_target_livebot(events, held_leverage=3.0).run())

    assert events == ["set_leverage", "book at 5.0"]


def test_a_leverage_moved_by_hand_is_set_back_before_the_strategy_books(
    create_margin_target_livebot, exchange
):
    events: list[str] = []

    asyncio.run(create_margin_target_livebot(events, held_leverage=2.0).run())

    exchange.set_leverage.assert_awaited_once_with(DOGE, 5.0)
    assert events[-1] == "book at 5.0"


def test_a_refused_leverage_is_warned_about_and_the_candle_still_trades(
    create_margin_target_livebot, exchange, caplog
):
    events: list[str] = []
    livebot = create_margin_target_livebot(events, held_leverage=3.0)
    exchange.set_leverage.side_effect = ExchangeRecoverableError("position open")

    with caplog.at_level(logging.WARNING):
        asyncio.run(livebot.run())

    assert "SetLeverageAction (DOGE/USDT:USDT)" in caplog.text
    assert events == ["book at 3.0"]
    exchange.place_market_order.assert_awaited_once()


@pytest.fixture
def create_booking_strategy(account: FuturesAccount) -> Callable[..., StrategyProtocol]:
    def _create_booking_strategy(
        symbol: Symbol,
        declared: Iterable[Symbol],
        book: Callable[[BookKeeper], None],
    ) -> StrategyProtocol:
        declared = list(declared)

        class Strategy(StrategyProtocol):
            market_type = "futures"

            async def setup(self, requirements):
                requirements.ohlcv.add(symbol, "1d")
                requirements.account.add(account, symbols=declared, positions=True)

            def generate_trading_signals(self, ohlcvs):
                pass

            def book_trading_actions(
                self, ohlcvs, snapshots, timestamp, bookkeeper, triggered_timeframes
            ):
                book(bookkeeper)

        return Strategy()

    return _create_booking_strategy


@pytest.fixture
def create_market_exit_strategy(
    account: FuturesAccount,
    exchange: FuturesExchangeProtocol,
    create_booking_strategy: Callable[..., StrategyProtocol],
) -> Callable[..., StrategyProtocol]:
    def _create_market_exit_strategy(
        symbol: Symbol, tags: Iterable[str]
    ) -> StrategyProtocol:
        tags = list(tags)
        if tags:
            _hold_short_once(exchange, symbol, float(len(tags)))

        def book(bookkeeper: BookKeeper) -> None:
            for tag in tags:
                bookkeeper.add(
                    account.short_exit(symbol, 1.0)
                    .reason("impulse short exit")
                    .tag(tag)
                    .build()
                )

        return create_booking_strategy(symbol, [symbol], book)

    return _create_market_exit_strategy


def test_an_exit_over_the_position_is_sent_reduce_only_with_its_surplus_after_it(
    account, exchange, create_booking_strategy
):
    symbol = Symbol.create("HYPE/USDT:USDT")
    strategy = create_booking_strategy(
        symbol,
        [symbol],
        lambda bookkeeper: bookkeeper.add(
            account.long_exit(symbol, 3.0, reduce_only=False).build()
        ),
    )
    exchange.get_open_positions.side_effect = [
        {symbol: _long_position(symbol, 2.0)},
        {},
    ]
    exchange.place_market_order.return_value = PlacedOrder(order_id="sent")

    _run_one_cycle(strategy)

    sent = [
        (call.kwargs["quantity"], call.kwargs["reduce_only"])
        for call in exchange.place_market_order.await_args_list
    ]
    assert sent == [(2.0, True), (1.0, False)]


def test_entries_refused_for_margin_in_one_cycle_are_one_warning(
    account, exchange, create_booking_strategy, caplog
):
    hype = Symbol.create("HYPE/USDT:USDT")
    doge = Symbol.create("DOGE/USDT:USDT")
    exchange.place_market_order.side_effect = InsufficientMarginError(
        "25202 Insufficient balance"
    )
    strategy = create_booking_strategy(
        hype,
        [hype, doge],
        lambda bookkeeper: [
            bookkeeper.add(account.long_entry(symbol, 1.0).build())
            for symbol in (hype, doge)
        ],
    )

    with caplog.at_level(logging.WARNING):
        _run_one_cycle(strategy)

    assert caplog.text.count("fully committed") == 1
    assert "2 not placed" in caplog.text


def _market_exit_placed_as(symbol: Symbol, *order_ids: str) -> AsyncMock:
    orders = iter(order_ids)

    async def place_market_order(**_kwargs):
        order_id = next(orders)
        fill = VenueFill(
            order_id=order_id, symbol=symbol, side=OrderSide.BUY, quantity=1.0
        )
        return PlacedOrder(order_id=order_id, get_fill=AsyncMock(return_value=fill))

    return AsyncMock(side_effect=place_market_order)


def _short_exit_execution(
    symbol: Symbol, order_id: str, minute: int, realised_profit: float
) -> Execution:
    return Execution(
        execution_id=f"{order_id}-execution",
        order_id=order_id,
        symbol=symbol,
        side=OrderSide.BUY,
        price=100.0,
        quantity=1.0,
        timestamp=datetime(2024, 1, 1, 5, minute, tzinfo=UTC),
        kind="market",
        realised_profit=realised_profit,
    )


def _run_one_cycle(strategy: StrategyProtocol, **livebot_arguments) -> None:
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])
    asyncio.run(LiveBot(strategy, ohlcv_provider, **livebot_arguments).run())


def test_a_market_fill_the_strategy_booked_reaches_subscribers_settled(
    exchange, create_market_exit_strategy
):
    symbol = Symbol.create("HYPE/USDT:USDT")
    exchange.place_market_order = _market_exit_placed_as(symbol, "order-1")
    exchange.get_executions_since = AsyncMock(
        return_value=[_short_exit_execution(symbol, "order-1", 1, 0.42)]
    )
    notifier = AsyncMock()

    _run_one_cycle(
        create_market_exit_strategy(symbol, ["4h-alpha"]), on_fill=[notifier]
    )

    notified_fill = notifier.await_args.args[0]
    assert notified_fill.effect == "close"
    assert notified_fill.realised_profit == 0.42
    assert notified_fill.source == "strategy"
    assert notified_fill.reason == "impulse short exit"
    assert tag_of(notified_fill.client_order_id) == "4h-alpha"


def test_a_booked_fill_is_reported_unsettled_when_the_executions_cannot_be_read(
    exchange, create_market_exit_strategy, caplog
):
    symbol = Symbol.create("HYPE/USDT:USDT")
    exchange.place_market_order = _market_exit_placed_as(symbol, "order-1")
    exchange.get_executions_since = AsyncMock(
        side_effect=[[], ExchangeRecoverableError("history unavailable")]
    )
    notifier = AsyncMock()

    with caplog.at_level(logging.WARNING):
        _run_one_cycle(
            create_market_exit_strategy(symbol, ["4h-alpha"]), on_fill=[notifier]
        )

    notified_fill = notifier.await_args.args[0]
    assert notified_fill.effect is None
    assert notified_fill.realised_profit is None
    assert "settlement of account" in caplog.text
    assert "history unavailable" in caplog.text


def test_orders_of_two_profiles_are_each_settled_by_one_read(
    exchange, create_market_exit_strategy
):
    symbol = Symbol.create("HYPE/USDT:USDT")
    exchange.place_market_order = _market_exit_placed_as(
        symbol, "order-1", "order-2", "order-3"
    )
    exchange.get_executions_since = AsyncMock(
        return_value=[
            _short_exit_execution(symbol, "order-1", 1, 0.42),
            _short_exit_execution(symbol, "order-2", 2, -0.80),
            _short_exit_execution(symbol, "order-3", 3, 1.10),
        ]
    )
    notifier = AsyncMock()

    _run_one_cycle(
        create_market_exit_strategy(symbol, ["4h-alpha", "4h-beta", "4h-gamma"]),
        on_fill=[notifier],
    )

    profits = {
        tag_of(call.args[0].client_order_id): call.args[0].realised_profit
        for call in notifier.await_args_list
    }
    assert profits == {"4h-alpha": 0.42, "4h-beta": -0.80, "4h-gamma": 1.10}
    assert exchange.get_executions_since.await_count == 2


def test_the_settlement_read_starts_at_the_closed_candle(
    exchange, create_market_exit_strategy
):
    symbol = Symbol.create("HYPE/USDT:USDT")
    exchange.place_market_order = _market_exit_placed_as(symbol, "order-1")
    exchange.get_executions_since = AsyncMock(return_value=[])

    _run_one_cycle(
        create_market_exit_strategy(symbol, ["4h-alpha"]), on_fill=[AsyncMock()]
    )

    settlement_read = exchange.get_executions_since.await_args_list[-1]
    assert settlement_read.args == (pd.Timestamp("2024-01-01", tz="UTC"), [symbol])


def test_a_booked_fill_is_reported_unsettled_when_the_settlement_read_breaks(
    exchange, create_market_exit_strategy, caplog
):
    symbol = Symbol.create("HYPE/USDT:USDT")
    exchange.place_market_order = _market_exit_placed_as(symbol, "order-1")
    exchange.get_executions_since = AsyncMock(side_effect=[[], ValueError("bad row")])
    notifier = AsyncMock()

    with caplog.at_level(logging.ERROR):
        _run_one_cycle(
            create_market_exit_strategy(symbol, ["4h-alpha"]), on_fill=[notifier]
        )

    assert notifier.await_args.args[0].effect is None
    assert "bad row" in caplog.text


def test_no_settlement_read_is_made_without_a_fill_subscriber(
    exchange, create_market_exit_strategy
):
    symbol = Symbol.create("HYPE/USDT:USDT")
    exchange.place_market_order = _market_exit_placed_as(symbol, "order-1")
    exchange.get_executions_since = AsyncMock(return_value=[])

    _run_one_cycle(create_market_exit_strategy(symbol, ["4h-alpha"]))

    exchange.get_executions_since.assert_not_awaited()


def test_a_cycle_that_booked_no_fill_reads_the_executions_once(
    exchange, create_market_exit_strategy
):
    symbol = Symbol.create("HYPE/USDT:USDT")
    exchange.get_executions_since = AsyncMock(return_value=[])

    _run_one_cycle(create_market_exit_strategy(symbol, []), on_fill=[AsyncMock()])

    assert exchange.get_executions_since.await_count == 1


def test_the_settlement_read_runs_beside_the_read_of_the_fill(
    exchange, create_market_exit_strategy
):
    symbol = Symbol.create("HYPE/USDT:USDT")
    settlement_read_started = asyncio.Event()
    reads: list[str] = []

    async def read_executions(*_args):
        reads.append("executions")
        if len(reads) == 1:
            return []
        settlement_read_started.set()
        return [_short_exit_execution(symbol, "order-1", 1, 0.42)]

    async def read_the_fill_once_the_settlement_read_started():
        await asyncio.wait_for(settlement_read_started.wait(), timeout=1)
        return VenueFill(
            order_id="order-1", symbol=symbol, side=OrderSide.BUY, quantity=1.0
        )

    exchange.place_market_order = AsyncMock(
        return_value=PlacedOrder(
            order_id="order-1", get_fill=read_the_fill_once_the_settlement_read_started
        )
    )
    exchange.get_executions_since = AsyncMock(side_effect=read_executions)
    notifier = AsyncMock()

    _run_one_cycle(
        create_market_exit_strategy(symbol, ["4h-alpha"]), on_fill=[notifier]
    )

    assert notifier.await_args.args[0].effect == "close"


@pytest.mark.parametrize(
    "shape", ["limit", "trigger"], ids=["resting_limit", "trigger_market"]
)
def test_an_order_that_rests_starts_no_settlement_read(account, exchange, shape):
    symbol = Symbol.create("HYPE/USDT:USDT")

    class Strategy(StrategyProtocol):
        market_type = "futures"

        async def setup(self, requirements):
            requirements.ohlcv.add(symbol, "1d")
            requirements.account.add(account, symbols=[symbol], positions=True)

        def generate_trading_signals(self, ohlcvs):
            pass

        def book_trading_actions(
            self, ohlcvs, snapshots, timestamp, bookkeeper, triggered_timeframes
        ):
            entry = account.long_entry(symbol, 1.0)
            if shape == "limit":
                bookkeeper.add(entry.limit(90.0).build())
            else:
                bookkeeper.add(entry.trigger(95.0).build())

    exchange.place_limit_order = AsyncMock(return_value=PlacedOrder(order_id="rest-1"))
    exchange.place_market_order = AsyncMock(return_value=PlacedOrder(order_id="rest-2"))
    exchange.get_executions_since = AsyncMock(return_value=[])

    _run_one_cycle(Strategy(), on_fill=[AsyncMock()])

    assert exchange.get_executions_since.await_count == 1


def test_a_limit_order_that_filled_on_placement_is_settled_when_its_fill_is_reported(
    account, exchange
):
    symbol = Symbol.create("HYPE/USDT:USDT")

    class Strategy(StrategyProtocol):
        market_type = "futures"

        async def setup(self, requirements):
            requirements.ohlcv.add(symbol, "1d")
            requirements.account.add(account, symbols=[symbol], positions=True)

        def generate_trading_signals(self, ohlcvs):
            pass

        def book_trading_actions(
            self, ohlcvs, snapshots, timestamp, bookkeeper, triggered_timeframes
        ):
            bookkeeper.add(account.short_exit(symbol, 1.0).limit(100.0).build())

    fill = VenueFill(
        order_id="order-1", symbol=symbol, side=OrderSide.BUY, quantity=1.0
    )
    exchange.place_limit_order = AsyncMock(
        return_value=PlacedOrder(
            order_id="order-1", get_fill=AsyncMock(return_value=fill)
        )
    )
    exchange.get_executions_since = AsyncMock(
        return_value=[_short_exit_execution(symbol, "order-1", 1, 0.42)]
    )
    _hold_short_once(exchange, symbol, 1.0)
    notifier = AsyncMock()

    _run_one_cycle(Strategy(), on_fill=[notifier])

    notified_fill = notifier.await_args.args[0]
    assert notified_fill.kind == "limit"
    assert notified_fill.effect == "close"
    assert notified_fill.realised_profit == 0.42


BTC = Symbol.create("BTC/USDT:USDT")
ETH = Symbol.create("ETH/USDT:USDT")
TAO = Symbol.create("TAO/USDT:USDT")
LISTED_SYMBOLS = frozenset({BTC, ETH})
TAO_NOT_LISTED = "TAO/USDT:USDT has no usable contract on the demo market of Bitget."


@pytest.fixture
def create_listing_livebot(
    account: FuturesAccount, exchange: Mock
) -> Callable[[], LiveBot]:
    def _create() -> LiveBot:
        async def get_margin_settings(symbols):
            return {
                symbol: MarginSettings(leverage=3.0, margin_mode=MarginMode.ISOLATED)
                for symbol in symbols
                if symbol in LISTED_SYMBOLS
            }

        exchange.get_margin_settings.side_effect = get_margin_settings

        class Strategy(ProfileStrategy[Profile]):
            market_type = "futures"

            def __init__(self):
                super().__init__(
                    account=account,
                    trading_system=TradingSystem(trading_mode=TradingMode.LIVE),
                    config_dir=None,
                    profiles=[
                        {"symbol": str(symbol), "timeframe": "1d"}
                        for symbol in (BTC, TAO, ETH)
                    ],
                )

            async def setup(self, requirements):
                symbols = [profile.symbol for profile in self.profiles]
                for symbol in symbols:
                    requirements.ohlcv.add(symbol, "1d")
                requirements.account.add(
                    account,
                    symbols=symbols,
                    margin_targets={symbol: ISOLATED_5X for symbol in symbols},
                )

            def book_profile_actions(
                self, profile, ohlcvs, account_snapshots, timestamp, bookkeeper
            ):
                ohlcvs.column(profile.symbol, profile.timeframe, "close")
                bookkeeper.add(account.long_entry(profile.symbol, 1.0))

        def fetch_ohlcv(symbol, timeframe):
            if symbol not in LISTED_SYMBOLS:
                raise SymbolNotListedError(TAO_NOT_LISTED)
            return _candles(["2024-01-01"])

        ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
        ohlcv_provider.fetch_ohlcv.side_effect = fetch_ohlcv
        return LiveBot(Strategy(), ohlcv_provider)

    return _create


def test_a_profile_on_an_unlisted_symbol_sits_out_while_the_others_trade(
    create_listing_livebot, exchange
):
    asyncio.run(create_listing_livebot().run())

    assert _placed_symbols(exchange) == {BTC, ETH}


def test_the_profile_on_an_unlisted_symbol_is_reported_with_the_symbol_and_the_market(
    create_listing_livebot, caplog
):
    with caplog.at_level(logging.WARNING):
        asyncio.run(create_listing_livebot().run())

    reports = [
        record for record in caplog.records if TAO_NOT_LISTED in record.getMessage()
    ]
    assert len(reports) == 1
    assert (
        reports[0]
        .getMessage()
        .startswith("TAO/USDT:USDT@1d: its profiles sit out this cycle")
    )
    assert reports[0].levelno == logging.ERROR


def test_a_leverage_target_on_an_unlisted_symbol_is_left_unset(
    create_listing_livebot, exchange
):
    asyncio.run(create_listing_livebot().run())

    set_for = {call.args[0] for call in exchange.set_leverage.await_args_list}
    assert set_for == {BTC, ETH}


@dataclass(frozen=True, kw_only=True)
class _RefusableProfile(Profile):
    refused: bool = False

    def __post_init__(self) -> None:
        if self.refused:
            raise ProfileConfigError("this configuration is refused")


def _refusing_strategy(
    account: FuturesAccount, **account_declarations: bool
) -> StrategyProtocol:
    class Strategy(ProfileStrategy[_RefusableProfile]):
        market_type = "futures"

        async def setup(self, requirements):
            symbols = [profile.symbol for profile in self.profiles]
            for symbol in symbols:
                requirements.ohlcv.add(symbol, "1d")
            requirements.account.add(account, symbols=symbols, **account_declarations)

        def book_profile_actions(
            self, profile, ohlcvs, account_snapshots, timestamp, bookkeeper
        ):
            bookkeeper.add(account.long_entry(profile.symbol, 1.0))

    return Strategy(
        account=account,
        trading_system=TradingSystem(trading_mode=TradingMode.LIVE),
        config_dir=None,
        profiles=[
            {"symbol": str(ETH), "timeframe": "1d", "refused": True},
            {"symbol": str(BTC), "timeframe": "1d"},
        ],
    )


@pytest.fixture
def create_refusing_livebot(
    account: FuturesAccount, exchange: Mock
) -> Callable[..., tuple[LiveBot, Mock]]:
    def _create(**account_declarations: bool) -> tuple[LiveBot, Mock]:
        exchange.place_market_order.return_value = PlacedOrder(
            order_id="order-1", get_fill=_bought
        )
        ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
        ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])
        strategy = _refusing_strategy(account, **account_declarations)
        return LiveBot(strategy, ohlcv_provider), ohlcv_provider

    return _create


def test_a_profile_its_class_refuses_sits_out_while_the_other_trades(
    create_refusing_livebot, exchange
):
    livebot, _ = create_refusing_livebot()

    asyncio.run(livebot.run())

    assert _placed_symbols(exchange) == {BTC}


def test_the_candles_of_a_refused_profile_are_not_fetched(create_refusing_livebot):
    livebot, ohlcv_provider = create_refusing_livebot()

    asyncio.run(livebot.run())

    fetched = {call.args[0] for call in ohlcv_provider.fetch_ohlcv.call_args_list}
    assert fetched == {BTC}


def test_a_refused_profile_is_named_by_one_error_line(create_refusing_livebot, caplog):
    with caplog.at_level(logging.ERROR):
        livebot, _ = create_refusing_livebot()
        asyncio.run(livebot.run())

    assert [record.getMessage() for record in caplog.records] == [
        "Strategy: profile 1 (ETH/USDT:USDT 1d): this configuration is refused; "
        "this profile sits out the run; "
        "correct its section in `bot.toml`"
    ]


def test_the_market_of_a_refused_profile_is_left_as_it_stands(
    create_refusing_livebot, exchange
):
    name_process("impulse-kraken", datetime(2026, 10, 22, tzinfo=UTC))
    _hold_a_market_nobody_declares(exchange, ETH, next_client_order_id("1d-alpha"))
    livebot, _ = create_refusing_livebot(
        positions=True, open_orders=True, executions=True
    )

    asyncio.run(livebot.run())

    assert _placed_symbols(exchange) == {BTC}
    exchange.cancel_order_by_id.assert_not_awaited()


def _placed_symbols(exchange: Mock) -> set[Symbol]:
    return {
        call.kwargs["symbol"] for call in exchange.place_market_order.await_args_list
    }


@dataclass(frozen=True, kw_only=True)
class _SizedProfile(Profile):
    sizing: SizingRule


type _Slot = str


SLOT_PROFILES = [
    {"symbol": str(ETH), "timeframe": "1d", "quantity": 1},
    {"symbol": str(BTC), "timeframe": "1d", "quantity": 1},
]


def _slot_failing_strategy(
    account: FuturesAccount,
    raised: dict[_Slot, BaseException],
    profiles: list[dict[str, object]],
) -> StrategyProtocol:
    class Strategy(ProfileStrategy[_SizedProfile]):
        market_type = "futures"

        async def setup(self, requirements):
            symbols = [profile.symbol for profile in self.profiles]
            for symbol in symbols:
                requirements.ohlcv.add(symbol, "1d")
            requirements.account.add(
                account,
                symbols=symbols,
                balances=True,
                sizing=[profile.sizing for profile in self.profiles],
            )

        def generate_general_signals(self, ohlcvs):
            if "generate_general_signals" in raised:
                raise raised["generate_general_signals"]

        def generate_profile_signals(self, profile, ohlcvs):
            if "generate_profile_signals" in raised and profile.symbol == ETH:
                raise raised["generate_profile_signals"]

        def book_general_actions(
            self, ohlcvs, account_snapshots, timestamp, bookkeeper, triggered_timeframes
        ):
            if "book_general_actions" in raised:
                raise raised["book_general_actions"]

        def book_profile_actions(
            self, profile, ohlcvs, account_snapshots, timestamp, bookkeeper
        ):
            if "book_profile_actions" in raised and profile.symbol == ETH:
                raise raised["book_profile_actions"]
            bookkeeper.add(
                account.long_entry(profile.symbol)
                .size(profile.sizing, 100.0, account_snapshots.of(account))
                .build()
            )

        def book_final_actions(
            self, ohlcvs, account_snapshots, timestamp, bookkeeper, triggered_timeframes
        ):
            if "book_final_actions" in raised:
                raise raised["book_final_actions"]

    return Strategy(
        account=account,
        trading_system=TradingSystem(trading_mode=TradingMode.LIVE),
        config_dir=None,
        profiles=profiles,
    )


@pytest.fixture
def run_slot_cycle(account: FuturesAccount, exchange: Mock) -> Callable[..., None]:
    def _run(
        raised: dict[_Slot, BaseException],
        profiles: list[dict[str, object]] = SLOT_PROFILES,
    ) -> None:
        exchange.get_balances.return_value = {
            "USDT": Balance(locked=0.0, total=10_000.0)
        }
        exchange.place_market_order.return_value = PlacedOrder(
            order_id="order-1", get_fill=_bought
        )
        ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
        ohlcv_provider.fetch_ohlcv.return_value = _candles(["2024-01-01"])
        strategy = _slot_failing_strategy(account, raised, profiles)
        asyncio.run(LiveBot(strategy, ohlcv_provider).run())

    return _run


PROFILE_SLOTS = ["generate_profile_signals", "book_profile_actions"]


@pytest.mark.parametrize("failing_slot", PROFILE_SLOTS)
@pytest.mark.parametrize(
    "critical",
    [ExchangeCriticalError("auth failed"), BotCriticalError("broken profile")],
)
def test_a_profile_slot_raising_a_critical_error_stops_the_bot(
    run_slot_cycle, exchange, failing_slot, critical
):
    with pytest.raises(type(critical)):
        run_slot_cycle({failing_slot: critical})

    exchange.place_market_order.assert_not_awaited()


@pytest.mark.parametrize(
    "failing_slot",
    ["generate_general_signals", "book_general_actions", "book_final_actions"],
)
def test_a_general_slot_raising_a_bot_critical_error_stops_the_bot(
    run_slot_cycle, failing_slot
):
    with pytest.raises(BotCriticalError, match="broken strategy"):
        run_slot_cycle({failing_slot: BotCriticalError("broken strategy")})


def test_an_entry_a_risk_ratio_refuses_for_want_of_a_stop_loss_sits_the_profile_out(
    run_slot_cycle, exchange, caplog
):
    risk_sized = {"symbol": str(ETH), "timeframe": "1d", "risk_ratio": 0.02}

    run_slot_cycle({}, [risk_sized, SLOT_PROFILES[1]])

    assert _placed_symbols(exchange) == {BTC}
    (record,) = (r for r in caplog.records if r.levelno >= logging.ERROR)
    assert record.getMessage().startswith(
        f"Profile {ETH}@1d sat out this candle: the booking slot raised "
        "ValueError: risk_ratio sizes from a stop-loss"
    )


def test_a_strategy_without_profiles_sizing_by_risk_with_no_stop_loss_is_logged_and_runs_on(
    exchange, account, caplog
):
    rule = RiskRatio(0.02)

    class Strategy(StrategyProtocol):
        market_type = "futures"

        async def setup(self, requirements):
            requirements.ohlcv.add(BTC, "1d")
            requirements.account.add(
                account, symbols=[BTC], balances=True, sizing=[rule]
            )

        def generate_trading_signals(self, ohlcvs):
            pass

        def book_trading_actions(
            self, ohlcvs, account_snapshots, timestamp, bookkeeper, triggered_timeframes
        ):
            bookkeeper.add(
                account.long_entry(BTC)
                .size(rule, 100.0, account_snapshots.of(account))
                .build()
            )

    exchange.get_balances.return_value = {"USDT": Balance(locked=0.0, total=10_000.0)}

    _run_one_cycle(Strategy())

    exchange.place_market_order.assert_not_awaited()
    (record,) = (r for r in caplog.records if r.levelno >= logging.ERROR)
    assert record.getMessage().startswith(
        "Internal error in action generation: risk_ratio sizes from a stop-loss"
    )


def test_an_order_under_one_quantity_step_is_reported_and_never_sent(
    exchange, account, caplog
):
    symbol = Symbol.create("DOGE/USDT:USDT")
    exchange.get_instrument.return_value = replace(
        exchange.get_instrument.return_value, quantity_step=1.0
    )

    class Strategy(StrategyProtocol):
        market_type = "futures"

        async def setup(self, requirements):
            requirements.ohlcv.add(symbol, "1d")
            requirements.account.add(account, symbols=[symbol])

        def generate_trading_signals(self, ohlcvs):
            pass

        def book_trading_actions(
            self, ohlcvs, account_snapshots, timestamp, bookkeeper, triggered_timeframes
        ):
            bookkeeper.add(account.long_entry(symbol, 0.4).build())

    with caplog.at_level(logging.WARNING):
        _run_one_cycle(Strategy())

    exchange.place_market_order.assert_not_awaited()
    assert "Order quantity 0.4 of DOGE/USDT:USDT is under one quantity step" in (
        caplog.text
    )


def _hold_short_once(
    exchange: FuturesExchangeProtocol, symbol: Symbol, quantity: float
) -> None:
    reads = iter([{symbol: _short_position(symbol, quantity)}])

    async def get_open_positions(
        _symbols: list[Symbol],
    ) -> dict[Symbol, PositionSnapshot]:
        return next(reads, {})

    exchange.get_open_positions.side_effect = get_open_positions


def _provider_of(timestamps_by_timeframe: dict[TimeFrame, list[str]]) -> Mock:
    provider = Mock(spec=OHLCVProviderProtocol)
    provider.fetch_ohlcv.side_effect = lambda _, timeframe: _candles(
        timestamps_by_timeframe[timeframe]
    )
    return provider


class _RecordingFileAtError(logging.Handler):
    def __init__(self, path: Path, seen: list[bool]) -> None:
        super().__init__(logging.ERROR)
        self._path = path
        self._seen = seen

    def emit(self, record: logging.LogRecord) -> None:
        self._seen.append(self._path.exists())


async def _report_cycle(
    strategy: StrategyProtocol, report_path: Path, **livebot_options: Any
) -> None:
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(
        ["2023-12-30", "2023-12-31", "2024-01-01"]
    )
    await LiveBot(
        strategy, ohlcv_provider, reported_file=report_path, **livebot_options
    ).run()


async def _report_cycle_kept_in_process(
    strategy: StrategyProtocol,
    kept_reports: dict[str, dict[str, ReportedOutside]],
    **livebot_options: Any,
) -> None:
    ohlcv_provider = Mock(spec=OHLCVProviderProtocol)
    ohlcv_provider.fetch_ohlcv.return_value = _candles(
        ["2023-12-30", "2023-12-31", "2024-01-01"]
    )
    await LiveBot(
        strategy, ohlcv_provider, kept_reports=kept_reports, **livebot_options
    ).run()


def _hand_report(account_name: str) -> dict[str, Any]:
    return {
        "version": 1,
        "accounts": {
            account_name: {
                "BTC/USDT:USDT": {
                    "steps": 100000000,
                    "fills": {"by-hand-1": "2024-01-01T05:00:00+00:00"},
                }
            }
        },
    }


def _sell_the_hands_quantity_back(
    exchange: Mock, client_order_id: str | None = None
) -> None:
    exchange.get_open_positions.return_value = {}
    exchange.get_executions_since.return_value = [
        *exchange.get_executions_since.return_value,
        Execution(
            execution_id="by-hand-2",
            order_id="by-hand-2",
            symbol=Symbol.create("BTC/USDT:USDT"),
            side=OrderSide.SELL,
            price=100.0,
            quantity=1.0,
            timestamp=datetime(2024, 1, 1, 6, tzinfo=UTC),
            client_order_id=client_order_id,
        ),
    ]
