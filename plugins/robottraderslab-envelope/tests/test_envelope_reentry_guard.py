import copy
import json
import logging
from collections.abc import Iterable, Mapping
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
import pytest

from robottraderslab import Symbol
from robottraderslab.indicators import sma
from robottraderslab.strategies import Execution, OHLCVs, OrderSide, PositionSide
from robottraderslab_envelope.reentry_guard import (
    ReentryGuard,
    ReentryState,
    compute_last_crossings,
)

BTC = Symbol.create("BTC/USDT:USDT")
ETH = Symbol.create("ETH/USDT:USDT")
TIMEFRAME = "1h"
BAR_START = "2024-01-01"
LONG = PositionSide.LONG
SHORT = PositionSide.SHORT
BOTH_SIDES = {LONG: "last_cross_long", SHORT: "last_cross_short"}
MIDNIGHT_TEXT = "2024-01-01T00:00:00"
MEMORY_KEY = "reentry"
PERIOD = 3
LOOKBACK = 2 * PERIOD


class TestReentryState:
    def test_allows_entry_when_side_not_locked(self):
        state = ReentryState(blocked_sides=frozenset())

        assert state.is_entry_allowed(LONG) is True
        assert state.is_entry_allowed(SHORT) is True

    def test_blocks_long_when_long_locked(self):
        state = ReentryState(blocked_sides=frozenset({LONG}))

        assert state.is_entry_allowed(LONG) is False
        assert state.is_entry_allowed(SHORT) is True

    def test_blocks_short_when_short_locked(self):
        state = ReentryState(blocked_sides=frozenset({SHORT}))

        assert state.is_entry_allowed(LONG) is True
        assert state.is_entry_allowed(SHORT) is False


class TestReentryGuard:
    def test_returns_empty_when_no_fills(self, guard):
        moments = _moments(3)
        ohlcvs = _ohlcvs([100.0, 101.0, 102.0], [100.0, 100.0, 100.0])

        reentry_state = _judge(guard, ohlcvs, [], moments[-1])

        assert reentry_state.blocked_sides == frozenset()

    def test_a_stop_loss_with_no_candle_closed_after_it_blocks_its_side(self, guard):
        ohlcvs = _ohlcvs([], [])
        fills = [_long_sl_fill(BTC, datetime(2024, 1, 1))]

        reentry_state = _judge(guard, ohlcvs, fills, datetime(2024, 1, 1))

        assert reentry_state.blocked_sides == frozenset({LONG})

    def test_a_long_stop_loss_blocks_its_side_with_no_clearance(self, guard):
        moments = _moments(3)
        ohlcvs = _ohlcvs([100.0, 99.0, 98.0], [100.0, 100.0, 100.0])
        fills = [_long_sl_fill(BTC, moments[0])]

        reentry_state = _judge(guard, ohlcvs, fills, moments[-1])

        assert reentry_state.blocked_sides == frozenset({LONG})

    def test_a_short_stop_loss_blocks_its_side_with_no_clearance(self, guard):
        moments = _moments(3)
        ohlcvs = _ohlcvs([100.0, 101.0, 102.0], [100.0, 100.0, 100.0])
        fills = [_short_sl_fill(BTC, moments[0])]

        reentry_state = _judge(guard, ohlcvs, fills, moments[-1])

        assert reentry_state.blocked_sides == frozenset({SHORT})

    def test_unblocks_long_when_close_rises_back_above_reference(self, guard):
        moments = _moments(3)
        ohlcvs = _ohlcvs([99.0, 98.0, 101.0], [100.0, 100.0, 100.0])
        fills = [_long_sl_fill(BTC, moments[0])]

        reentry_state = _judge(guard, ohlcvs, fills, moments[-1])

        assert reentry_state.blocked_sides == frozenset()

    def test_unblocks_short_when_close_falls_back_below_reference(self, guard):
        moments = _moments(3)
        ohlcvs = _ohlcvs([101.0, 102.0, 99.0], [100.0, 100.0, 100.0])
        fills = [_short_sl_fill(BTC, moments[0])]

        reentry_state = _judge(guard, ohlcvs, fills, moments[-1])

        assert reentry_state.blocked_sides == frozenset()

    def test_ignores_bars_after_the_current_one(self, guard):
        moments = _moments(3)
        ohlcvs = _ohlcvs([99.0, 98.0, 101.0], [100.0, 100.0, 100.0])
        fills = [_long_sl_fill(BTC, moments[0])]

        reentry_state = _judge(guard, ohlcvs, fills, moments[1])

        assert reentry_state.blocked_sides == frozenset({LONG})

    def test_ignores_the_bar_the_stop_loss_fired_on(self, guard):
        moments = _moments(2)
        ohlcvs = _ohlcvs([101.0, 99.0], [100.0, 100.0])
        fills = [_long_sl_fill(BTC, moments[0])]

        reentry_state = _judge(guard, ohlcvs, fills, moments[-1])

        assert reentry_state.blocked_sides == frozenset({LONG})

    def test_a_stop_loss_a_hundred_candles_old_with_no_cross_keeps_its_side_blocked(
        self, guard
    ):
        candles = 101
        moments = _moments(candles)
        ohlcvs = _ohlcvs([99.0] * candles, [100.0] * candles)
        fills = [_long_sl_fill(BTC, moments[0])]

        reentry_state = _judge(guard, ohlcvs, fills, moments[-1])

        assert reentry_state.blocked_sides == frozenset({LONG})

    def test_a_cross_before_the_stop_loss_does_not_clear_it(self, guard):
        moments = _moments(4)
        ohlcvs = _ohlcvs([101.0, 99.0, 98.0, 97.0], [100.0] * 4)
        fills = [_long_sl_fill(BTC, moments[1])]

        reentry_state = _judge(guard, ohlcvs, fills, moments[-1])

        assert reentry_state.blocked_sides == frozenset({LONG})

    def test_a_cross_far_after_the_stop_loss_clears_it(self, guard):
        candles = 101
        moments = _moments(candles)
        closes = [99.0] * (candles - 1) + [101.0]
        ohlcvs = _ohlcvs(closes, [100.0] * candles)
        fills = [_long_sl_fill(BTC, moments[0])]

        reentry_state = _judge(guard, ohlcvs, fills, moments[-1])

        assert reentry_state.blocked_sides == frozenset()

    def test_a_cleared_side_stays_open_until_its_next_stop_loss(self, guard):
        moments = _moments(5)
        crossed = _ohlcvs([99.0, 98.0, 101.0, 100.5, 100.2], [100.0] * 5)
        fell_back = _ohlcvs([99.0, 98.0, 99.0, 98.0, 97.0], [100.0] * 5)
        fills = [_long_sl_fill(BTC, moments[0])]
        _judge(guard, crossed, fills, moments[2])

        cleared = _judge(guard, fell_back, fills, moments[-1])
        stopped_again = _judge(
            guard, fell_back, [_long_sl_fill(BTC, moments[3])], moments[-1]
        )

        assert cleared.blocked_sides == frozenset()
        assert stopped_again.blocked_sides == frozenset({LONG})

    def test_a_stop_loss_stays_remembered_after_it_leaves_the_fills(self, guard):
        moments = _moments(4)
        ohlcvs = _ohlcvs([99.0, 98.0, 97.0, 96.0], [100.0] * 4)
        _judge(guard, ohlcvs, [_long_sl_fill(BTC, moments[0])], moments[1])

        reentry_state = _judge(guard, ohlcvs, [], moments[-1])

        assert reentry_state.blocked_sides == frozenset({LONG})

    def test_an_older_stop_loss_given_later_does_not_replace_the_newer_one(self, guard):
        moments = _moments(5)
        ohlcvs = _ohlcvs([99.0, 98.0, 101.0, 99.0, 98.0], [100.0] * 5)
        _judge(guard, ohlcvs, [_long_sl_fill(BTC, moments[3])], moments[-1])

        reentry_state = _judge(
            guard, ohlcvs, [_long_sl_fill(BTC, moments[0])], moments[-1]
        )

        assert reentry_state.blocked_sides == frozenset({LONG})

    def test_the_latest_of_several_stop_losses_given_at_once_decides_the_lock(
        self, guard
    ):
        moments = _moments(5)
        ohlcvs = _ohlcvs([99.0, 98.0, 101.0, 99.0, 98.0], [100.0] * 5)
        fills = [
            _long_sl_fill(BTC, moments[0]),
            _long_sl_fill(BTC, moments[3]),
            _long_sl_fill(BTC, moments[1]),
        ]

        reentry_state = _judge(guard, ohlcvs, fills, moments[-1])

        assert reentry_state.blocked_sides == frozenset({LONG})

    def test_a_later_stop_loss_replaces_a_lock_that_no_close_has_cleared(self, guard):
        moments = _moments(5)
        ohlcvs = _ohlcvs([99.0, 98.0, 101.0, 99.0, 98.0], [100.0] * 5)
        _judge(guard, ohlcvs, [_long_sl_fill(BTC, moments[0])], moments[1])

        reentry_state = _judge(
            guard, ohlcvs, [_long_sl_fill(BTC, moments[3])], moments[-1]
        )

        assert reentry_state.blocked_sides == frozenset({LONG})

    def test_locks_both_sides_independently(self, guard):
        moments = _moments(4)
        ohlcvs = _ohlcvs([100.0, 99.0, 100.5, 101.0], [100.0] * 4)
        fills = [_long_sl_fill(BTC, moments[0]), _short_sl_fill(BTC, moments[2])]

        reentry_state = _judge(guard, ohlcvs, fills, moments[-1])

        assert reentry_state.blocked_sides == frozenset({SHORT})

    def test_a_side_the_profile_does_not_trade_is_left_unchanged(
        self, guard, strategy_memory
    ):
        moments = _moments(3)
        ohlcvs = _ohlcvs([100.0, 99.0, 98.0], [100.0] * 3)
        fills = [_long_sl_fill(BTC, moments[0])]

        reentry_state = guard.state_for(
            BTC,
            TIMEFRAME,
            {SHORT: BOTH_SIDES[SHORT]},
            ohlcvs,
            fills,
            moments[-1],
        )

        assert strategy_memory == {}
        assert reentry_state.blocked_sides == frozenset()

    def test_locks_a_side_stopped_after_the_last_close(self, guard):
        moments = _moments(3)
        ohlcvs = _ohlcvs([100.0, 101.0, 102.0], [100.0] * 3)
        stopped_at = (moments[-1] + timedelta(seconds=1)).tz_localize("UTC")
        fills = [_long_sl_fill(BTC, stopped_at.to_pydatetime())]

        reentry_state = _judge(guard, ohlcvs, fills, moments[-1])

        assert reentry_state.blocked_sides == frozenset({LONG})

    def test_a_close_back_across_the_reference_clears_a_stop_filled_after_the_last_close(
        self, guard
    ):
        moments = _moments(5)
        ohlcvs = _ohlcvs([100.0, 99.0, 98.0, 99.0, 101.0], [100.0] * 5)
        fills = [_long_sl_fill(BTC, moments[2].to_pydatetime() + timedelta(seconds=1))]

        reentry_state = _judge(guard, ohlcvs, fills, moments[4])

        assert reentry_state.blocked_sides == frozenset()

    def test_reads_the_candles_of_the_latest_store(self, guard):
        moments = _moments(3)
        stale = _ohlcvs([100.0, 99.0, 98.0], [100.0] * 3)
        fresh = _ohlcvs([100.0, 99.0, 101.0], [100.0] * 3)
        fills = [_long_sl_fill(BTC, moments[0])]

        _judge(guard, stale, fills, moments[-1])
        reentry_state = _judge(guard, fresh, fills, moments[-1])

        assert reentry_state.blocked_sides == frozenset()


class TestReentryGuardMemory:
    def test_a_lock_is_written_as_utc_text_with_its_state(self, guard, strategy_memory):
        moments = _moments(3)
        ohlcvs = _ohlcvs([100.0, 99.0, 98.0], [100.0] * 3)
        paris_morning = datetime(2024, 1, 1, 1, tzinfo=timezone(timedelta(hours=1)))

        _judge(guard, ohlcvs, [_long_sl_fill(BTC, paris_morning)], moments[-1])

        assert strategy_memory == {
            MEMORY_KEY: {BTC: {"long": {"stopped_at": MIDNIGHT_TEXT, "cleared": False}}}
        }

    def test_a_side_that_clears_is_written_as_cleared(self, guard, strategy_memory):
        moments = _moments(3)
        ohlcvs = _ohlcvs([99.0, 98.0, 101.0], [100.0] * 3)

        _judge(guard, ohlcvs, [_long_sl_fill(BTC, moments[0])], moments[-1])

        assert strategy_memory[MEMORY_KEY][BTC]["long"] == {
            "stopped_at": moments[0].isoformat(),
            "cleared": True,
        }

    def test_the_memory_changes_only_when_a_side_locks_clears_or_meets_a_later_stop(
        self, guard, strategy_memory
    ):
        moments = _moments(8)
        ohlcvs = _ohlcvs(
            [99.0, 98.0, 97.0, 101.0, 100.5, 99.0, 98.0, 97.0], [100.0] * 8
        )
        first_stop = [_long_sl_fill(BTC, moments[0])]
        later_stop = [_long_sl_fill(BTC, moments[5])]
        calls = [
            ([], moments[1]),
            (first_stop, moments[1]),
            (first_stop, moments[2]),
            (first_stop, moments[3]),
            (first_stop, moments[4]),
            (first_stop, moments[7]),
            (later_stop, moments[7]),
            (later_stop, moments[7]),
        ]

        written = _memory_changes(guard, strategy_memory, ohlcvs, calls)

        assert written == [False, True, False, True, False, False, True, False]

    def test_a_guard_built_on_the_memory_of_another_keeps_the_lock(
        self, guard, strategy_memory
    ):
        moments = _moments(4)
        ohlcvs = _ohlcvs([99.0, 98.0, 97.0, 96.0], [100.0] * 4)
        _judge(guard, ohlcvs, [_long_sl_fill(BTC, moments[0])], moments[1])
        restored = ReentryGuard.from_memory(_through_json(strategy_memory))

        reentry_state = _judge(restored, ohlcvs, [], moments[-1])

        assert reentry_state.blocked_sides == frozenset({LONG})

    def test_a_restored_lock_compares_with_the_fill_that_wrote_it(
        self, guard, strategy_memory
    ):
        moments = _moments(5)
        crossed = _ohlcvs([99.0, 98.0, 101.0, 100.5, 100.2], [100.0] * 5)
        fell_back = _ohlcvs([99.0, 98.0, 99.0, 98.0, 97.0], [100.0] * 5)
        stop_loss = _long_sl_fill(BTC, moments[0].tz_localize("UTC").to_pydatetime())
        _judge(guard, crossed, [stop_loss], moments[2])
        restored = ReentryGuard.from_memory(_through_json(strategy_memory))

        reentry_state = _judge(restored, fell_back, [stop_loss], moments[-1])

        assert reentry_state.blocked_sides == frozenset()

    def test_a_restored_lock_gives_way_to_a_later_fill(self, guard, strategy_memory):
        moments = _moments(5)
        crossed = _ohlcvs([99.0, 98.0, 101.0, 100.5, 100.2], [100.0] * 5)
        fell_back = _ohlcvs([99.0, 98.0, 99.0, 98.0, 97.0], [100.0] * 5)
        _judge(guard, crossed, [_long_sl_fill(BTC, moments[0])], moments[2])
        restored = ReentryGuard.from_memory(_through_json(strategy_memory))
        later = _long_sl_fill(BTC, moments[3].tz_localize("UTC").to_pydatetime())

        reentry_state = _judge(restored, fell_back, [later], moments[-1])

        assert reentry_state.blocked_sides == frozenset({LONG})

    def test_building_a_guard_changes_nothing(self):
        held = {
            MEMORY_KEY: {
                BTC: {"long": {"stopped_at": "not a moment", "cleared": False}},
                ETH: 3,
            }
        }
        before = copy.deepcopy(held)

        ReentryGuard.from_memory(held)

        assert held == before

    def test_an_entry_of_a_symbol_the_call_does_not_name_is_kept(self, strategy_memory):
        moments = _moments(3)
        ohlcvs = _ohlcvs([100.0, 99.0, 98.0], [100.0] * 3)
        eth_entry = {"stopped_at": MIDNIGHT_TEXT, "cleared": False}
        strategy_memory[MEMORY_KEY] = {ETH: {"short": eth_entry}}

        _judge(
            ReentryGuard.from_memory(strategy_memory),
            ohlcvs,
            [_long_sl_fill(BTC, moments[0])],
            moments[-1],
        )

        assert strategy_memory[MEMORY_KEY][ETH] == {"short": eth_entry}

    @pytest.mark.parametrize(
        ("entry", "error_name"),
        [
            ({"stopped_at": "soon", "cleared": False}, "ValueError"),
            ({"cleared": False}, "KeyError"),
            (
                {"stopped_at": "0001-01-01T00:00:00+01:00", "cleared": False},
                "OverflowError",
            ),
            ({"stopped_at": MIDNIGHT_TEXT, "cleared": "no"}, "ValueError"),
            ({"stopped_at": 5, "cleared": False}, "TypeError"),
            ("locked", "ValueError"),
        ],
    )
    def test_an_entry_that_cannot_be_read_is_counted_absent_and_named_in_a_warning(
        self, entry, error_name, caplog
    ):
        moments = _moments(3)
        ohlcvs = _ohlcvs([100.0, 99.0, 98.0], [100.0] * 3)
        held = {MEMORY_KEY: {BTC: {"long": entry}}}

        with caplog.at_level(logging.WARNING):
            restored = ReentryGuard.from_memory(held)

        reentry_state = _judge(restored, ohlcvs, [], moments[-1])
        assert reentry_state.blocked_sides == frozenset()
        assert [record.levelno for record in caplog.records] == [logging.WARNING]
        assert f"{BTC} long" in caplog.records[0].message
        assert error_name in caplog.records[0].message

    def test_an_unknown_side_is_counted_absent_and_named_in_a_warning(self, caplog):
        held = {MEMORY_KEY: {BTC: {"sideways": {"stopped_at": MIDNIGHT_TEXT}}}}

        with caplog.at_level(logging.WARNING):
            ReentryGuard.from_memory(held)

        assert [record.levelno for record in caplog.records] == [logging.WARNING]
        assert f"{BTC} sideways" in caplog.records[0].message

    @pytest.mark.parametrize(
        "held",
        [
            {MEMORY_KEY: 5},
            {MEMORY_KEY: {BTC: 5}},
            {MEMORY_KEY: MappingProxyType({})},
            {MEMORY_KEY: {BTC: MappingProxyType({})}},
        ],
    )
    def test_a_section_that_is_not_an_object_is_ignored_with_a_warning(
        self, held, caplog
    ):
        with caplog.at_level(logging.WARNING):
            ReentryGuard.from_memory(held)

        assert [record.levelno for record in caplog.records] == [logging.WARNING]

    def test_the_next_lock_replaces_an_entry_that_could_not_be_read(
        self, strategy_memory
    ):
        moments = _moments(3)
        ohlcvs = _ohlcvs([100.0, 99.0, 98.0], [100.0] * 3)
        strategy_memory[MEMORY_KEY] = {BTC: {"long": "locked"}}

        _judge(
            ReentryGuard.from_memory(strategy_memory),
            ohlcvs,
            [_long_sl_fill(BTC, moments[0])],
            moments[-1],
        )

        assert strategy_memory[MEMORY_KEY][BTC]["long"]["cleared"] is False

    def test_the_next_lock_replaces_a_section_that_is_not_an_object(
        self, strategy_memory
    ):
        moments = _moments(3)
        ohlcvs = _ohlcvs([100.0, 99.0, 98.0], [100.0] * 3)
        strategy_memory[MEMORY_KEY] = 5

        _judge(
            ReentryGuard.from_memory(strategy_memory),
            ohlcvs,
            [_long_sl_fill(BTC, moments[0])],
            moments[-1],
        )

        assert strategy_memory[MEMORY_KEY][BTC]["long"]["cleared"] is False


class TestReentryGuardLogging:
    def test_logs_suspension_once_while_block_persists(self, guard, caplog):
        moments = _moments(3)
        ohlcvs = _ohlcvs([100.0, 99.0, 98.0], [100.0] * 3)
        fills = [_long_sl_fill(BTC, moments[0])]

        with caplog.at_level(logging.INFO):
            _judge(guard, ohlcvs, fills, moments[1])
            _judge(guard, ohlcvs, fills, moments[2])

        assert len(caplog.records) == 1
        assert "long entries suspended" in caplog.records[0].message

    def test_logs_resumption_when_block_clears(self, guard, caplog):
        moments = _moments(3)
        ohlcvs = _ohlcvs([99.0, 98.0, 101.0], [100.0] * 3)
        fills = [_long_sl_fill(BTC, moments[0])]

        with caplog.at_level(logging.INFO):
            _judge(guard, ohlcvs, fills, moments[1])
            _judge(guard, ohlcvs, fills, moments[2])

        messages = [record.message for record in caplog.records]
        assert len(messages) == 2
        assert "long entries suspended" in messages[0]
        assert "long entries resumed" in messages[1]

    def test_no_logging_while_never_locked(self, guard, caplog):
        moments = _moments(3)
        ohlcvs = _ohlcvs([100.0, 101.0, 102.0], [100.0] * 3)

        with caplog.at_level(logging.INFO):
            _judge(guard, ohlcvs, [], moments[-1])

        assert len(caplog.records) == 0

    def test_a_guard_built_on_a_kept_lock_does_not_log_it_again(
        self, guard, strategy_memory, caplog
    ):
        moments = _moments(3)
        ohlcvs = _ohlcvs([100.0, 99.0, 98.0], [100.0] * 3)
        fills = [_long_sl_fill(BTC, moments[0])]
        with caplog.at_level(logging.INFO):
            _judge(guard, ohlcvs, fills, moments[1])
            restored = ReentryGuard.from_memory(_through_json(strategy_memory))
            caplog.clear()

            _judge(restored, ohlcvs, fills, moments[2])

        assert len(caplog.records) == 0


class TestComputeLastCrossings:
    def test_a_long_side_clears_on_a_close_above_the_reference(self):
        close = np.array([99.0, 101.0, 99.0, 99.0])
        reference = np.full(4, 100.0)

        crossings = compute_last_crossings(close, reference)

        assert crossings[LONG].tolist() == [-1, 1, 1, 1]

    def test_a_short_side_clears_on_a_close_below_the_reference(self):
        close = np.array([101.0, 99.0, 101.0, 101.0])
        reference = np.full(4, 100.0)

        crossings = compute_last_crossings(close, reference)

        assert crossings[SHORT].tolist() == [-1, 1, 1, 1]

    def test_a_close_on_the_reference_crosses_nothing(self):
        close = np.array([100.0, 100.0])
        reference = np.full(2, 100.0)

        crossings = compute_last_crossings(close, reference)

        assert crossings[LONG].tolist() == [-1, -1]
        assert crossings[SHORT].tolist() == [-1, -1]

    def test_a_close_under_an_unset_reference_crosses_nothing(self):
        close = np.array([101.0, 99.0, 101.0])
        reference = np.array([np.nan, np.nan, 100.0])

        crossings = compute_last_crossings(close, reference)

        assert crossings[LONG].tolist() == [-1, -1, 2]
        assert crossings[SHORT].tolist() == [-1, -1, -1]

    def test_keeps_the_latest_crossing_over_a_long_stretch_without_one(self):
        close = np.array([101.0] + [99.0] * 100)
        reference = np.full(101, 100.0)

        crossings = compute_last_crossings(close, reference)

        assert crossings[LONG][-1] == 0


class TestAStopLossAcrossCycles:
    def test_each_cycle_of_a_fresh_guard_on_the_kept_memory_blocks_the_side(self):
        closes = [100.0] * LOOKBACK + [90.0] * 100
        stop_loss = _long_sl_fill(BTC, _moments(len(closes))[LOOKBACK])

        blocked_cycles = _blocked_cycles(closes, stop_loss)

        assert blocked_cycles == [True] * (len(closes) - LOOKBACK)


@pytest.fixture
def strategy_memory() -> dict[str, Any]:
    return {}


@pytest.fixture
def guard(strategy_memory: dict[str, Any]) -> ReentryGuard:
    return ReentryGuard.from_memory(strategy_memory)


def _moments(count: int) -> pd.DatetimeIndex:
    return _bars(count) + pd.Timedelta(hours=1)


def _bars(count: int) -> pd.DatetimeIndex:
    return pd.date_range(BAR_START, periods=count, freq="1h")


def _memory_changes(
    guard: ReentryGuard,
    strategy_memory: dict[str, Any],
    ohlcvs: OHLCVs,
    calls: Iterable[tuple[Iterable[Execution], datetime]],
) -> list[bool]:
    changes = []
    for fills, timestamp in calls:
        before = copy.deepcopy(strategy_memory)
        _judge(guard, ohlcvs, fills, timestamp)
        changes.append(strategy_memory != before)
    return changes


def _blocked_cycles(closes: list[float], stop_loss: Execution) -> list[bool]:
    """Judge the long side on each cycle's window with a guard built on the memory kept so far."""
    moments = _moments(len(closes))
    kept: dict[str, Any] = {}
    blocked = []
    for newest in range(LOOKBACK, len(closes)):
        window = _window(closes, newest - LOOKBACK, newest + 1)
        fills = [stop_loss] if newest == LOOKBACK else []
        cycle_memory = _through_json(kept)
        state = _judge(
            ReentryGuard.from_memory(cycle_memory), window, fills, moments[newest]
        )
        kept = cycle_memory
        blocked.append(LONG in state.blocked_sides)
    return blocked


def _through_json(strategy_memory: Mapping[str, Any]) -> dict[str, Any]:
    restored: dict[str, Any] = json.loads(json.dumps(strategy_memory))
    return restored


def _ohlcvs(closes: list[float], references: Iterable[float]) -> OHLCVs:
    frame = pd.DataFrame({"close": closes}, index=_bars(len(closes)))
    return _store(frame, pd.Series(references).to_numpy())


def _window(closes: list[float], first: int, stop: int) -> OHLCVs:
    frame = pd.DataFrame(
        {"close": closes[first:stop]}, index=_bars(len(closes))[first:stop]
    )
    return _store(frame, sma(frame["close"].to_numpy(), PERIOD))


def _store(frame: pd.DataFrame, references: Any) -> OHLCVs:
    ohlcvs = OHLCVs({TIMEFRAME: {BTC: frame}})
    crossings = compute_last_crossings(frame["close"].to_numpy(), references)
    for side, column in BOTH_SIDES.items():
        ohlcvs.add_column(BTC, TIMEFRAME, column, crossings[side])
    return ohlcvs


def _judge(
    guard: ReentryGuard,
    ohlcvs: OHLCVs,
    fills: Iterable[Execution],
    timestamp: datetime,
) -> ReentryState:
    return guard.state_for(BTC, TIMEFRAME, BOTH_SIDES, ohlcvs, fills, timestamp)


def _long_sl_fill(symbol: Symbol, timestamp: datetime) -> Execution:
    return Execution(
        execution_id="sl-long",
        order_id="sl-long",
        symbol=symbol,
        side=OrderSide.SELL,
        price=100.0,
        quantity=1.0,
        timestamp=timestamp,
        kind="stop-loss",
    )


def _short_sl_fill(symbol: Symbol, timestamp: datetime) -> Execution:
    return Execution(
        execution_id="sl-short",
        order_id="sl-short",
        symbol=symbol,
        side=OrderSide.BUY,
        price=100.0,
        quantity=1.0,
        timestamp=timestamp,
        kind="stop-loss",
    )
