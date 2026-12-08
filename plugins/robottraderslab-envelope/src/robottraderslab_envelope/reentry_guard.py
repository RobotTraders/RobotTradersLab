import logging
from collections.abc import Iterable, Mapping, MutableMapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

import numpy as np
import numpy.typing as npt

from robottraderslab import Symbol, TimeFrame
from robottraderslab.strategies import Execution, OHLCVs, PositionSide

from .profile_config import ProfileConfig

logger = logging.getLogger(__name__)

_MEMORY_KEY = "reentry"
_STOPPED_AT = "stopped_at"
_CLEARED = "cleared"
_CLEARANCE_DIRECTION = {PositionSide.LONG: "above", PositionSide.SHORT: "below"}
_NO_CROSSING = -1


@dataclass(frozen=True, slots=True)
class ReentryState:
    """Per-symbol re-entry snapshot.

    After a stop-loss fires on a side, that side is added to `blocked_sides`
    and new entries on that side are blocked until price closes back across
    the moving average in the opposite direction. Long and short lock
    independently, so the set can contain either, both, or neither.
    """

    blocked_sides: frozenset[PositionSide]

    def is_entry_allowed(self, side: PositionSide) -> bool:
        """Report whether the side may be entered."""
        return side not in self.blocked_sides


@dataclass(frozen=True, slots=True)
class _SideLock:
    stopped_at: datetime
    cleared: bool


type _LockKey = tuple[str, PositionSide]


class ReentryGuard:
    """Blocks re-entry after a stop-loss until price closes back across the reference.

    A side is blocked from its latest stop-loss until a candle opened after it
    closes back across the reference, however many candles that takes. The
    guard keeps the latest stop-loss of each symbol and side and whether a close
    has cleared it, so a stop-loss that has left the fills of a later call still
    blocks its side, and a cleared side stays open until its next stop-loss.

    What the guard keeps lives in the memory it is given: it reads the memory
    once, when it is built with `from_memory`, and writes into it each time a
    side locks, clears or meets a later stop-loss, and at no other time. A guard
    built on the memory another left behind judges as the one that left it.
    """

    def __init__(
        self,
        strategy_memory: MutableMapping[str, Any],
        locks: dict[_LockKey, _SideLock],
    ) -> None:
        """Take the memory the guard writes into and the locks it starts from.

        Args:
            strategy_memory: The object the guard keeps its locks in.
            locks: What the guard knows of each symbol and side, as
                `from_memory` reads it from the memory.
        """
        self._strategy_memory = strategy_memory
        self._locks = locks

    @classmethod
    def from_memory(cls, strategy_memory: MutableMapping[str, Any]) -> "ReentryGuard":
        """Build a guard on the memory, starting from the locks it holds.

        Args:
            strategy_memory: The object the guard keeps its locks in. An entry of
                it that cannot be read is logged and counted absent; building
                the guard leaves the memory as it is.
        """
        return cls(strategy_memory, _read_locks(strategy_memory))

    def state_for(
        self,
        symbol: Symbol,
        timeframe: TimeFrame,
        crossing_columns: Mapping[PositionSide, str],
        ohlcvs: OHLCVs,
        stop_loss_fills: Iterable[Execution],
        timestamp: datetime,
    ) -> ReentryState:
        """Update the locks of the symbol from the fills and the closes, and return its state.

        Every side of `crossing_columns` is updated at each call, and the
        memory changes only when one of them locks, clears or meets a later
        stop-loss. The state returned blocks each of those sides that is locked.

        Args:
            crossing_columns: Each side the profile trades, with the column
                holding, at every candle, the index of the latest candle that
                closed across the reference to clear that side, or -1 when
                none has.
            ohlcvs: Candles holding the columns of `crossing_columns`.
            stop_loss_fills: Stop-loss fills of the symbol. A fill stamped after `timestamp` is a stop-loss the
                venue filled once that candle had closed; it blocks its side
                until a later close clears it.
            timestamp: The moment the current candle closed. Candles closing
                after it are ignored.
        """
        stopped_at = _latest_stop_loss_by_side(stop_loss_fills)
        for side, column in crossing_columns.items():
            before = self._locks.get((symbol, side))
            side_lock = _meet_stop_loss(before, stopped_at.get(side))
            if (
                side_lock is not None
                and not side_lock.cleared
                and not _is_blocked(
                    ohlcvs, symbol, timeframe, column, side_lock.stopped_at, timestamp
                )
            ):
                side_lock = replace(side_lock, cleared=True)
            if side_lock is not None and side_lock != before:
                self._keep(symbol, side, side_lock)
                _log_change(symbol, side, before, side_lock, timestamp)
        return ReentryState(
            blocked_sides=frozenset(
                side for side in crossing_columns if self._is_locked(symbol, side)
            )
        )

    def _is_locked(self, symbol: Symbol, side: PositionSide) -> bool:
        side_lock = self._locks.get((symbol, side))
        return side_lock is not None and not side_lock.cleared

    def _keep(self, symbol: Symbol, side: PositionSide, side_lock: _SideLock) -> None:
        self._locks[symbol, side] = side_lock
        by_side = _memory_section(
            _memory_section(self._strategy_memory, _MEMORY_KEY), symbol
        )
        by_side[side.value] = {
            _STOPPED_AT: side_lock.stopped_at.isoformat(),
            _CLEARED: side_lock.cleared,
        }


def add_crossing_columns(
    profile: ProfileConfig, ohlcvs: OHLCVs, reference: npt.NDArray[np.float64]
) -> None:
    """Store, for each side the profile trades, its latest candle to close across the reference."""
    latest_crosses = compute_last_crossings(
        ohlcvs.column(profile.symbol, profile.timeframe, "close"), reference
    )
    for side, column in profile.last_cross_columns.items():
        ohlcvs.add_column(
            profile.symbol, profile.timeframe, column, latest_crosses[side]
        )


def compute_last_crossings(
    close: npt.NDArray[np.float64], reference: npt.NDArray[np.float64]
) -> dict[PositionSide, npt.NDArray[np.int64]]:
    """Return each side's index of the latest candle that cleared it, at every candle.

    A side clears on a candle that closed across the reference, and holds -1
    until the first. A stopped long side clears on a close above the reference
    and a stopped short side on a close below it. A candle whose reference is
    unset crosses nothing. `reference` holds one value per candle of `close`,
    and so does each returned array.
    """
    candle_indexes = np.arange(close.size)
    return {
        PositionSide.LONG: _latest(close > reference, candle_indexes),
        PositionSide.SHORT: _latest(close < reference, candle_indexes),
    }


def _read_locks(strategy_memory: Mapping[str, Any]) -> dict[_LockKey, _SideLock]:
    if _MEMORY_KEY not in strategy_memory:
        return {}
    by_symbol = _stored_object(strategy_memory[_MEMORY_KEY], repr(_MEMORY_KEY))
    if by_symbol is None:
        return {}
    locks: dict[_LockKey, _SideLock] = {}
    for symbol, by_side in by_symbol.items():
        locks.update(_read_symbol_locks(symbol, by_side))
    return locks


def _read_symbol_locks(symbol: str, stored: Any) -> dict[_LockKey, _SideLock]:
    by_side = _stored_object(stored, f"of {symbol}")
    if by_side is None:
        return {}
    locks: dict[_LockKey, _SideLock] = {}
    for side_name, stored_lock in by_side.items():
        try:
            locks[symbol, PositionSide(side_name)] = _read_lock(stored_lock)
        except (KeyError, OverflowError, TypeError, ValueError) as error:
            logger.warning(
                f"Re-entry memory of {symbol} {side_name} is not read, "
                f"counted absent: {error!r}"
            )
    return locks


def _read_lock(stored_lock: Any) -> _SideLock:
    if not isinstance(stored_lock, Mapping):
        raise ValueError("the entry is not an object")
    cleared = stored_lock[_CLEARED]
    if not isinstance(cleared, bool):
        raise ValueError("`cleared` is neither true nor false")
    return _SideLock(_utc(datetime.fromisoformat(stored_lock[_STOPPED_AT])), cleared)


def _latest_stop_loss_by_side(
    stop_loss_fills: Iterable[Execution],
) -> dict[PositionSide, datetime]:
    latest: dict[PositionSide, datetime] = {}
    for fill in stop_loss_fills:
        position_side = _closed_position_side(fill)
        moment = _utc(fill.timestamp)
        if moment > latest.get(position_side, datetime.min):
            latest[position_side] = moment
    return latest


def _closed_position_side(fill: Execution) -> PositionSide:
    return (
        PositionSide.SHORT
        if fill.side == PositionSide.SHORT.closing_side
        else PositionSide.LONG
    )


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment
    return moment.astimezone(UTC).replace(tzinfo=None)


def _meet_stop_loss(
    side_lock: _SideLock | None, stopped_at: datetime | None
) -> _SideLock | None:
    if stopped_at is None or (
        side_lock is not None and stopped_at <= side_lock.stopped_at
    ):
        return side_lock
    return _SideLock(stopped_at, cleared=False)


def _is_blocked(
    ohlcvs: OHLCVs,
    symbol: Symbol,
    timeframe: TimeFrame,
    crossing_column: str,
    stopped_at: datetime,
    timestamp: datetime,
) -> bool:
    """A candle opened at or after the stop-loss clears it.

    The candle the stop-loss fired in does not, and a stop-loss filled after
    the last close has no candle after it.
    """
    span = ohlcvs.candles_between(symbol, timeframe, timestamp, after=stopped_at)
    if span.stop == 0:
        return True
    last_crossing = ohlcvs.column(symbol, timeframe, crossing_column)[span.stop - 1]
    return bool(last_crossing < span.start)


def _log_change(
    symbol: Symbol,
    side: PositionSide,
    before: _SideLock | None,
    side_lock: _SideLock,
    timestamp: datetime,
) -> None:
    if not side_lock.cleared:
        logger.info(
            f"{symbol}: {side.value} entries suspended after stop-loss at "
            f"{side_lock.stopped_at}, waiting for a close back "
            f"{_CLEARANCE_DIRECTION[side]} the moving average",
        )
    elif before is not None and not before.cleared:
        logger.info(
            f"{symbol}: {side.value} entries resumed at {timestamp}, close "
            f"crossed back {_CLEARANCE_DIRECTION[side]} the moving average",
        )


def _stored_object(stored: Any, description: str) -> dict[str, Any] | None:
    if isinstance(stored, dict):
        return stored
    logger.warning(f"Re-entry memory {description} is not an object, ignored")
    return None


def _memory_section(memory: MutableMapping[str, Any], key: str) -> dict[str, Any]:
    stored = memory.get(key)
    if not isinstance(stored, dict):
        stored = memory[key] = {}
    return stored


def _latest(
    crossed: npt.NDArray[np.bool_], candle_indexes: npt.NDArray[np.intp]
) -> npt.NDArray[np.int64]:
    return np.maximum.accumulate(np.where(crossed, candle_indexes, _NO_CROSSING))
