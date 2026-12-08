import asyncio
import inspect
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from itertools import chain
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pandas as pd
import pytest
from simulated_backtest import (
    EARLIEST_EXECUTION,
    LEVERAGE,
    SERIES_START,
    TIMEFRAME,
    WARM_UP_CANDLES,
    Candle,
    create_backtester,
    create_envelope,
    create_exchange,
    crossing_columns,
    csv_of,
    make_profile,
)

from robottraderslab import Symbol
from robottraderslab.backtester.simulator import SimulatedFuturesExchange
from robottraderslab.live.livebot import LiveBot
from robottraderslab.live.strategy_memory import read_memory
from robottraderslab.ohlcv_provider import CSVOHLCVProvider
from robottraderslab.strategies import (
    AccountSnapshots,
    BookKeeper,
    Execution,
    OHLCVs,
    OrderSide,
    PositionSide,
    TradingMode,
)
from robottraderslab.strategies.futures import PositionSnapshot
from robottraderslab_envelope import EnvelopeStrategy
from robottraderslab_envelope.profile_config import ProfileConfig
from robottraderslab_envelope.reentry_guard import ReentryGuard, compute_last_crossings

BTC = Symbol.create("BTC/USDT:USDT")
STOPPED_CANDLE = WARM_UP_CANDLES + 1
CANDLES_HELD_BLOCKED = 100
CROSSING_CANDLE = STOPPED_CANDLE + CANDLES_HELD_BLOCKED + 1
SHORT_STOPPED_CANDLE = WARM_UP_CANDLES + 1
LONG_FILLED_CANDLE = WARM_UP_CANDLES + 2
LONG_EXITED_CANDLE = WARM_UP_CANDLES + 4
FALL_PER_CANDLE = 0.5
QUIET_CANDLES = 3
CROSSING_RISE = 2.0
LIVE_WINDOW_CANDLES = 7
LIQUIDATION_REACH = 0.5
UNTOUCHED = 0
MEMORY_FILE_NAME = "bot.memory.json"
ALL_AVERAGES = ["SMA", "WMA", "DCM", "EMA"]
CYCLE_REQUESTS = [
    "get_instrument",
    "get_account_state",
    "get_open_positions",
    "get_open_orders",
    "get_balances",
    "get_margin_settings",
    "get_executions_since",
    "get_instrument",
    "set_leverage",
    "place_orders",
    "place_limit_order",
    "get_executions_since",
]


@dataclass(frozen=True)
class Backtest:
    """What a real backtest booked and filled."""

    long_verdicts: list[bool]
    short_verdicts: list[bool]
    fills: list[Execution]

    @property
    def stop_losses(self) -> list[Execution]:
        """The stop-loss fills among them."""
        return [fill for fill in self.fills if fill.kind == "stop-loss"]


class TestAStopLossHeldUntilTheCross:
    @pytest.fixture
    def backtest(self) -> Backtest:
        return _run_backtest(_series_holding_a_stop_loss(), "SMA")

    def test_the_long_side_stays_blocked_in_a_backtest_until_a_close_crosses_back(
        self, backtest
    ):
        blocked_stretch = backtest.long_verdicts[
            STOPPED_CANDLE : STOPPED_CANDLE + CANDLES_HELD_BLOCKED + 1
        ]

        assert blocked_stretch == [False] * (CANDLES_HELD_BLOCKED + 1)

    def test_the_close_back_across_the_reference_frees_the_long_side(self, backtest):
        assert backtest.long_verdicts[CROSSING_CANDLE] is True

    @pytest.mark.parametrize("average_type", ALL_AVERAGES)
    def test_live_cycles_sharing_the_file_book_on_every_candle_what_a_backtest_books(
        self, average_type, memory_file
    ):
        candles = _series_holding_a_stop_loss()
        backtest = _run_backtest(candles, average_type)

        cycles = _live_cycles(candles, average_type, backtest.fills, memory_file)

        assert [cycle.booked_long for cycle in cycles] == (
            backtest.long_verdicts[STOPPED_CANDLE:]
        )

    @pytest.mark.parametrize("average_type", ALL_AVERAGES)
    def test_live_cycles_sharing_the_file_book_no_long_until_a_close_crosses_back(
        self, average_type, memory_file
    ):
        candles = _series_holding_a_stop_loss()
        backtest = _run_backtest(candles, average_type)

        cycles = _live_cycles(candles, average_type, backtest.fills, memory_file)

        blocked_cycles = cycles[: CANDLES_HELD_BLOCKED + 1]
        assert [cycle.booked_long for cycle in blocked_cycles] == (
            [False] * (CANDLES_HELD_BLOCKED + 1)
        )

    def test_the_file_is_written_only_when_a_side_locks_or_clears(
        self, backtest, memory_file
    ):
        candles = _series_holding_a_stop_loss()

        written = _written_per_cycle(candles, backtest.fills, memory_file)

        expected = [False] * (len(candles) - STOPPED_CANDLE)
        expected[0] = True
        expected[CROSSING_CANDLE - STOPPED_CANDLE] = True
        assert written == expected

    def test_a_cycle_reads_the_executions_from_the_start_of_its_window_and_sends_exactly_these_requests(
        self, backtest, memory_file
    ):
        candle_frame = _frame_of(_series_holding_a_stop_loss())
        seen = candle_frame.iloc[: STOPPED_CANDLE + 1]

        cycle = _run_live_cycle(seen, "SMA", backtest.fills, memory_file)

        window_start = seen.index[-LIVE_WINDOW_CANDLES].tz_localize(None)
        newest_candle = seen.index[-1].tz_localize(None)
        reads = [
            pd.Timestamp(read).tz_localize(None) for read in cycle.executions_reads
        ]
        assert reads == [window_start, newest_candle]
        assert cycle.candle_reads == 1
        assert cycle.requests == CYCLE_REQUESTS

    def test_a_lock_restored_from_the_file_compares_with_the_fill_that_wrote_it(
        self, backtest, memory_file
    ):
        candles = _series_holding_a_stop_loss()
        _live_cycles(candles, "SMA", backtest.fills, memory_file)

        blocked_sides = _blocked_after_restoring(
            candles, backtest.stop_losses, memory_file
        )

        assert blocked_sides == frozenset()

    def test_a_stop_loss_a_second_after_a_restored_lock_locks_its_side_again(
        self, backtest, memory_file
    ):
        candles = _series_holding_a_stop_loss()
        _live_cycles(candles, "SMA", backtest.fills, memory_file)
        stop_loss = backtest.stop_losses[0]
        a_second_later = replace(
            stop_loss, timestamp=stop_loss.timestamp + timedelta(seconds=1)
        )

        blocked_sides = _blocked_after_restoring(candles, [a_second_later], memory_file)

        assert blocked_sides == frozenset({PositionSide.LONG})


class TestAShortStoppedThenALongHeld:
    @pytest.fixture
    def backtest(self) -> Backtest:
        return _run_backtest(_series_of_a_short_stopped_then_a_long_held(), "SMA")

    def test_the_short_side_is_blocked_after_its_stop_loss(self, backtest):
        assert backtest.short_verdicts[SHORT_STOPPED_CANDLE] is False

    def test_the_long_is_held_through_a_close_below_the_average(self, backtest):
        held_candles = backtest.short_verdicts[
            SHORT_STOPPED_CANDLE + 1 : LONG_EXITED_CANDLE
        ]

        assert held_candles == [False] * len(held_candles)

    def test_the_short_side_is_free_once_the_long_has_exited(self, backtest):
        after_the_exit = backtest.short_verdicts[LONG_EXITED_CANDLE:]

        assert after_the_exit == [True] * len(after_the_exit)

    def test_live_cycles_sharing_the_file_free_the_short_side_when_the_backtest_does(
        self, backtest, memory_file
    ):
        candles = _series_of_a_short_stopped_then_a_long_held()

        cycles = _live_cycles(
            candles,
            "SMA",
            backtest.fills,
            memory_file,
            held=_long_held_between(backtest.fills),
        )

        assert [cycle.booked_short for cycle in cycles] == (
            backtest.short_verdicts[SHORT_STOPPED_CANDLE:]
        )


class TestABacktestInALiveBotsFolder:
    def test_a_backtest_reads_and_writes_no_file_and_judges_as_in_any_folder(
        self, tmp_path
    ):
        candles = _series_holding_a_stop_loss()
        clean = _run_backtest(candles, "SMA")
        memory_file = tmp_path / ".rtlab" / MEMORY_FILE_NAME
        memory_file.parent.mkdir()
        memory_file.write_text(_stale_lock_file())
        os.utime(memory_file, ns=(UNTOUCHED, UNTOUCHED))
        before = memory_file.read_text()

        in_the_folder = _run_backtest(candles, "SMA", config_dir=tmp_path)

        assert in_the_folder.long_verdicts == clean.long_verdicts
        assert memory_file.read_text() == before
        assert memory_file.stat().st_mtime_ns == UNTOUCHED
        assert sorted(path.name for path in tmp_path.rglob("*")) == [
            ".rtlab",
            MEMORY_FILE_NAME,
        ]


BOTH_SIDES = crossing_columns(BTC)


@dataclass(frozen=True)
class LiveCycle:
    """What one live cycle booked and read from the venue."""

    booked_long: bool
    booked_short: bool
    executions_reads: list[datetime]
    candle_reads: int
    requests: list[str]


class _ExchangeHoldingFills(SimulatedFuturesExchange):
    """A venue whose executions read returns, of the fills it is handed, those stamped at or after the moment asked, and that may hold a long."""

    _fills: list[Execution]
    _held: PositionSnapshot | None
    _executions_reads: list[datetime]
    _requests: list[str]

    def __getattribute__(self, name: str) -> Any:
        attribute = super().__getattribute__(name)
        if not name.startswith("_") and inspect.iscoroutinefunction(attribute):
            self._requests.append(name)
        return attribute

    @property
    def executions_reads(self) -> list[datetime]:
        return self._executions_reads

    @property
    def requests(self) -> list[str]:
        return self._requests

    async def get_executions_since(
        self, since: datetime, symbols: Iterable[Symbol]
    ) -> list[Execution]:
        self._executions_reads.append(since)
        return [fill for fill in self._fills if fill.timestamp >= since]

    async def get_open_positions(
        self, symbols: Iterable[Symbol], *, with_protections: bool = False
    ) -> dict[Symbol, PositionSnapshot]:
        return {} if self._held is None else {BTC: self._held}

    def hold(self, fills: list[Execution], held: PositionSnapshot | None) -> None:
        self._fills = fills
        self._held = held
        self._executions_reads = []
        self._requests = []


class _ProviderOfTheSeries:
    """Serves the newest candles of the series seen, as a live window."""

    def __init__(self, seen: pd.DataFrame) -> None:
        self._seen = seen
        self._reads = 0

    @property
    def reads(self) -> int:
        return self._reads

    def fetch_ohlcv(self, symbol: Symbol, timeframe: str) -> pd.DataFrame:
        self._reads += 1
        return self._seen.iloc[-LIVE_WINDOW_CANDLES:]


@pytest.fixture
def memory_file(tmp_path: Path) -> Path:
    return tmp_path / ".rtlab" / MEMORY_FILE_NAME


class _RecordingEnvelope(EnvelopeStrategy):
    """An Envelope that records whether it booked a long and a short entry rung on each candle."""

    def __init__(self, **settings: Any) -> None:
        super().__init__(**settings)
        self._long_verdicts: list[bool] = []
        self._short_verdicts: list[bool] = []

    @property
    def long_verdicts(self) -> list[bool]:
        return self._long_verdicts

    @property
    def short_verdicts(self) -> list[bool]:
        return self._short_verdicts

    def book_profile_actions(
        self,
        profile: ProfileConfig,
        ohlcvs: OHLCVs,
        account_snapshots: AccountSnapshots,
        timestamp: datetime,
        bookkeeper: BookKeeper,
    ) -> None:
        super().book_profile_actions(
            profile, ohlcvs, account_snapshots, timestamp, bookkeeper
        )
        self._long_verdicts.append(bool(_entry_rungs(bookkeeper, OrderSide.BUY)))
        self._short_verdicts.append(bool(_entry_rungs(bookkeeper, OrderSide.SELL)))


def _run_backtest(
    candles: list[Candle], average_type: str, config_dir: Path = Path("bot-config-dir")
) -> Backtest:
    """Run a real backtest and return whether it booked a long and a short entry rung on each candle."""
    simulated_exchange = create_exchange(SimulatedFuturesExchange)
    envelope_strategy = create_envelope(
        _RecordingEnvelope,
        simulated_exchange,
        make_profile(BTC) | {"average_type": average_type},
        "limit",
        config_dir=config_dir,
        update_mode="cancel_replace",
    )
    _run_to_the_last_candle(envelope_strategy, simulated_exchange, candles)
    fills = simulated_exchange.simulation_engine.get_executions_since(
        EARLIEST_EXECUTION
    )
    return Backtest(
        envelope_strategy.long_verdicts, envelope_strategy.short_verdicts, fills
    )


def _run_to_the_last_candle(
    envelope_strategy: EnvelopeStrategy,
    simulated_exchange: SimulatedFuturesExchange,
    candles: list[Candle],
) -> None:
    end = SERIES_START + timedelta(hours=len(candles))
    backtester = create_backtester(
        envelope_strategy,
        simulated_exchange,
        CSVOHLCVProvider(file=csv_of(candles), symbol=BTC, timeframe=TIMEFRAME),
        f"{SERIES_START:%Y-%m-%d %H:%M:%S}",
        f"{end:%Y-%m-%d %H:%M:%S}",
    )
    asyncio.run(backtester.run())


def _series_holding_a_stop_loss() -> list[Candle]:
    """Build a dip that fills and stops the long rung, then a hundred candles under the average.

    One close above the average follows them.
    """
    warm_up: list[Candle] = [(100.0, 100.5, 99.5, 100.0)] * WARM_UP_CANDLES
    stopped: list[Candle] = [
        (99.0, 99.5, 94.0, 94.5),
        (94.5, 95.0, 90.0, 90.5),
    ]
    closes = [
        90.5 - FALL_PER_CANDLE * step for step in range(1, CANDLES_HELD_BLOCKED + 1)
    ]
    falling: list[Candle] = [
        (close + FALL_PER_CANDLE, close + FALL_PER_CANDLE + 0.1, close - 0.1, close)
        for close in closes
    ]
    crossing_close = closes[-1] + CROSSING_RISE
    crossing: list[Candle] = [
        (closes[-1], crossing_close + 0.2, closes[-1] - 0.1, crossing_close)
    ]
    quiet: list[Candle] = [
        (crossing_close, crossing_close + 0.2, crossing_close - 0.2, crossing_close)
    ] * QUIET_CANDLES
    return warm_up + stopped + falling + crossing + quiet


def _live_cycles(
    candles: list[Candle],
    average_type: str,
    fills: list[Execution],
    memory_file: Path,
    held: Mapping[int, PositionSnapshot] = MappingProxyType({}),
) -> list[LiveCycle]:
    """Run a live cycle on each candle from the first stop-loss on, all sharing the file."""
    candle_frame = _frame_of(candles)
    return [
        _run_live_cycle(
            candle_frame.iloc[: newest + 1],
            average_type,
            fills,
            memory_file,
            held=held.get(newest),
        )
        for newest in range(STOPPED_CANDLE, len(candles))
    ]


def _written_per_cycle(
    candles: list[Candle], fills: list[Execution], memory_file: Path
) -> list[bool]:
    candle_frame = _frame_of(candles)
    written = []
    for newest in range(STOPPED_CANDLE, len(candles)):
        _mark_untouched(memory_file)
        _run_live_cycle(candle_frame.iloc[: newest + 1], "SMA", fills, memory_file)
        written.append(
            memory_file.exists() and memory_file.stat().st_mtime_ns != UNTOUCHED
        )
    return written


def _frame_of(candles: list[Candle]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": [candle[0] for candle in candles],
            "high": [candle[1] for candle in candles],
            "low": [candle[2] for candle in candles],
            "close": [candle[3] for candle in candles],
            "volume": [1000.0] * len(candles),
        },
        index=pd.date_range(SERIES_START, periods=len(candles), freq="1h"),
    )


def _run_live_cycle(
    seen: pd.DataFrame,
    average_type: str,
    fills: list[Execution],
    memory_file: Path,
    *,
    held: PositionSnapshot | None = None,
) -> LiveCycle:
    """Run one real live cycle, a fresh process holding the window of the candles seen.

    The clock stands on the close of the newest candle seen. The provider serves
    the newest candles as its window, and the venue serves, of the fills it is
    handed, those stamped at or after the moment the cycle reads from.
    """
    holding_exchange = create_exchange(_ExchangeHoldingFills)
    holding_exchange.hold(fills, held)
    holding_exchange.simulation_engine.enable_execution_recording()
    series_provider = _ProviderOfTheSeries(seen)
    envelope_strategy = create_envelope(
        EnvelopeStrategy,
        holding_exchange,
        make_profile(BTC) | {"average_type": average_type},
        "limit",
        trading_mode=TradingMode.LIVE,
    )
    moment = seen.index[-1].to_pydatetime() + timedelta(hours=1)

    asyncio.run(
        LiveBot(
            envelope_strategy,
            series_provider,  # type: ignore[arg-type]
            clock=lambda: moment,
            memory_file=memory_file,
        ).run()
    )

    requests = list(holding_exchange.requests)
    resting = asyncio.run(holding_exchange.get_open_orders([BTC]))
    return LiveCycle(
        booked_long=_rests(resting, OrderSide.BUY),
        booked_short=_rests(resting, OrderSide.SELL),
        executions_reads=holding_exchange.executions_reads,
        candle_reads=series_provider.reads,
        requests=requests,
    )


def _blocked_after_restoring(
    candles: list[Candle], stop_losses: list[Execution], memory_file: Path
) -> frozenset[PositionSide]:
    """Judge a window that fell back after the stop with a guard built on the file."""
    fell_back = _window_that_fell_back_after_the_stop(candles)
    restored = ReentryGuard.from_memory(read_memory(memory_file))
    reentry_state = restored.state_for(
        BTC,
        TIMEFRAME,
        BOTH_SIDES,
        fell_back,
        stop_losses,
        fell_back.timestamps(BTC, TIMEFRAME)[-1].astype(datetime),
    )
    return reentry_state.blocked_sides


def _window_that_fell_back_after_the_stop(candles: list[Candle]) -> OHLCVs:
    candle_frame = _frame_of(candles).iloc[
        STOPPED_CANDLE : STOPPED_CANDLE + LIVE_WINDOW_CANDLES
    ]
    ohlcvs = OHLCVs({TIMEFRAME: {BTC: candle_frame}})
    reference = [float("nan")] * len(candle_frame)
    crossings = compute_last_crossings(
        candle_frame["close"].to_numpy(), pd.Series(reference).to_numpy()
    )
    for side, column in BOTH_SIDES.items():
        ohlcvs.add_column(BTC, TIMEFRAME, column, crossings[side])
    return ohlcvs


def _series_of_a_short_stopped_then_a_long_held() -> list[Candle]:
    """Build a short stopped out, then a long held through a close below the average.

    The long exits on a candle closing above the average, so the only close below it
    since the stop-loss came while the long was held.
    """
    warm_up: list[Candle] = [(100.0, 100.5, 99.5, 100.0)] * WARM_UP_CANDLES
    short_stopped: list[Candle] = [
        (100.0, 106.0, 100.0, 105.5),
        (105.5, 110.0, 105.0, 109.8),
    ]
    long_held: list[Candle] = [
        (109.8, 110.0, 97.0, 108.0),
        (104.0, 104.5, 100.0, 100.5),
    ]
    long_exited: list[Candle] = [(100.5, 109.0, 100.5, 108.0)]
    quiet: list[Candle] = [(108.0, 108.5, 107.5, 108.0)] * 4
    return warm_up + short_stopped + long_held + long_exited + quiet


def _long_held_between(fills: Iterable[Execution]) -> dict[int, PositionSnapshot]:
    """Return the long the venue held on each candle between its entry and its exit."""
    entry = next(
        fill for fill in fills if fill.side == OrderSide.BUY and fill.kind == "limit"
    )
    held = PositionSnapshot(
        symbol=BTC,
        side=PositionSide.LONG,
        quantity=entry.quantity,
        average_entry_price=entry.price,
        entry_time=entry.timestamp,
        leverage=LEVERAGE,
        liquidation_price=entry.price * LIQUIDATION_REACH,
        stop_loss_price=None,
        take_profit_price=None,
    )
    return {candle: held for candle in range(LONG_FILLED_CANDLE, LONG_EXITED_CANDLE)}


def _stale_lock_file() -> str:
    return (
        '{"version": 1, "memory": {"reentry": {"BTC/USDT:USDT": '
        '{"long": {"stopped_at": "2024-01-01T00:00:00", "cleared": false}}}}}'
    )


def _entry_rungs(bookkeeper: BookKeeper, side: OrderSide) -> list[Any]:
    orders = chain.from_iterable(
        _orders_of(action) for action in bookkeeper.list_actions()
    )
    return [
        order
        for order in orders
        if order.symbol == BTC and order.side == side and not order.reduce_only
    ]


def _orders_of(action: Any) -> list[Any]:
    return list(getattr(action, "orders", []))


def _mark_untouched(memory_file: Path) -> None:
    if memory_file.exists():
        os.utime(memory_file, ns=(UNTOUCHED, UNTOUCHED))


def _rests(orders: Iterable[Any], side: OrderSide) -> bool:
    return any(order.side == side and not order.reduce_only for order in orders)
