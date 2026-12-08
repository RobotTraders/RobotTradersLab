import copy
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from live_cycle_helpers import BTC, make_provider, messages_at

from robottraderslab import TimeFrame
from robottraderslab.exceptions import (
    ExchangeCriticalError,
    ExchangeRecoverableError,
    ExchangeTransientError,
)
from robottraderslab.futures import FuturesAccount
from robottraderslab.live.livebot import LiveBot
from robottraderslab.live.strategy_memory import read_memory, write_memory
from robottraderslab.strategies import (
    AccountSnapshots,
    BookKeeper,
    OHLCVs,
    StrategyProtocol,
    StrategyRequirements,
)

MIDNIGHT = datetime(2026, 1, 1, tzinfo=UTC)
A_MINUTE_PAST_MIDNIGHT = datetime(2026, 1, 1, 0, 1, tzinfo=UTC)
LOCK = {"reentry": {"BTC/USDT:USDT": {"long": {"cleared": False}}}}
RELEASED = {"reentry": {"BTC/USDT:USDT": {"long": {"cleared": True}}}}


class RememberingStrategy(StrategyProtocol):
    """A strategy that keeps `requirements.memory` and changes it as it books.

    `setup` is handed a copy of what it declares into: each call's memory is
    kept in `seen_in_setup` before `fail_setup` and `change_in_setup` act on it,
    and `book_trading_actions` replaces the memory's content with `booked`.
    """

    market_type = "futures"

    def __init__(
        self,
        account: FuturesAccount,
        *,
        booked: dict[str, Any] | None = None,
        change_in_setup: dict[str, Any] | None = None,
        fail_setup: int = 0,
    ) -> None:
        self._account = account
        self._booked = booked
        self._change_in_setup = change_in_setup
        self._fail_setup = fail_setup
        self._memory: dict[str, Any] = {}
        self._seen_in_setup: list[dict[str, Any]] = []

    @property
    def seen_in_setup(self) -> list[dict[str, Any]]:
        return self._seen_in_setup

    def book_trading_actions(
        self,
        ohlcvs: OHLCVs,
        account_snapshots: AccountSnapshots,
        timestamp: datetime,
        bookkeeper: BookKeeper,
        triggered_timeframes: list[TimeFrame],
    ) -> None:
        if self._booked is not None:
            self._memory.clear()
            self._memory.update(self._booked)

    def generate_trading_signals(self, ohlcvs: OHLCVs) -> None:
        """Compute no signal."""

    async def setup(self, requirements: StrategyRequirements) -> None:
        self._seen_in_setup.append(copy.deepcopy(requirements.memory))
        self._memory = requirements.memory
        if self._change_in_setup is not None:
            self._memory.update(self._change_in_setup)
        if len(self._seen_in_setup) <= self._fail_setup:
            raise ExchangeTransientError("the venue is straining")
        requirements.ohlcv.add(BTC, "1d")
        requirements.account.add(
            self._account, symbols=[BTC], positions=True, open_orders=True
        )


@pytest.fixture
def memory_path(tmp_path: Path) -> Path:
    return tmp_path / ".rtlab" / "bot.memory.json"


@pytest.fixture
def run_cycle(
    account: FuturesAccount, memory_path: Path
) -> Callable[..., RememberingStrategy]:
    """Run one cycle of a `RememberingStrategy` kept in `memory_path`, return it."""

    async def run(
        *,
        moment: datetime = MIDNIGHT,
        provider: Mock | None = None,
        memory_file: Path | None = memory_path,
        dry_run: bool = False,
        **strategy_options: Any,
    ) -> RememberingStrategy:
        strategy = RememberingStrategy(account, **strategy_options)
        bot = LiveBot(
            strategy,
            provider or make_provider(),
            clock=lambda: moment,
            dry_run=dry_run,
            memory_file=memory_file,
            base_delay=0,
        )
        await bot.run()
        return strategy

    return run


async def test_setup_is_handed_what_the_file_holds(run_cycle, memory_path):
    write_memory(memory_path, LOCK)

    strategy = await run_cycle()

    assert strategy.seen_in_setup == [LOCK]


async def test_a_first_cycle_finds_the_memory_empty(run_cycle, memory_path):
    strategy = await run_cycle()

    assert strategy.seen_in_setup == [{}]


async def test_a_retry_of_setup_is_handed_the_file_again_not_what_the_attempt_left(
    run_cycle, memory_path
):
    write_memory(memory_path, LOCK)

    strategy = await run_cycle(change_in_setup={"reentry": "half done"}, fail_setup=1)

    assert strategy.seen_in_setup == [LOCK, LOCK]


async def test_the_memory_the_strategy_changes_is_written_back(run_cycle, memory_path):
    write_memory(memory_path, LOCK)

    await run_cycle(booked=RELEASED)

    assert read_memory(memory_path) == RELEASED


async def test_a_first_write_creates_the_file(run_cycle, memory_path):
    await run_cycle(booked=LOCK)

    assert read_memory(memory_path) == LOCK


async def test_a_cycle_that_changes_nothing_leaves_the_file_as_it_is(
    run_cycle, memory_path
):
    memory_path.parent.mkdir()
    untouched = '{"memory":{"reentry":{}},"version":1}'
    memory_path.write_text(untouched)

    await run_cycle(booked={"reentry": {}})

    assert memory_path.read_text() == untouched


async def test_a_cycle_that_changes_nothing_creates_no_file(run_cycle, memory_path):
    await run_cycle()

    assert not memory_path.exists()


async def test_a_dry_run_reads_the_file_and_writes_nothing(run_cycle, memory_path):
    write_memory(memory_path, LOCK)
    before = memory_path.read_text()

    strategy = await run_cycle(booked=RELEASED, dry_run=True)

    assert strategy.seen_in_setup == [LOCK]
    assert memory_path.read_text() == before


async def test_a_cycle_where_no_declared_candle_closes_keeps_a_change_made_in_setup(
    run_cycle, memory_path
):
    await run_cycle(change_in_setup=LOCK, moment=A_MINUTE_PAST_MIDNIGHT)

    assert read_memory(memory_path) == LOCK


async def test_a_cycle_whose_candles_cannot_be_fetched_keeps_a_change_made_in_setup(
    run_cycle, memory_path
):
    provider = make_provider({BTC: ExchangeRecoverableError("the venue is down")})

    await run_cycle(change_in_setup=LOCK, provider=provider)

    assert read_memory(memory_path) == LOCK


async def test_a_cycle_with_no_memory_file_reads_and_writes_nothing(
    run_cycle, tmp_path
):
    strategy = await run_cycle(booked=LOCK, memory_file=None)

    assert strategy.seen_in_setup == [{}]
    assert list(tmp_path.iterdir()) == []


async def test_a_cycle_that_raises_after_a_change_still_keeps_the_change(
    run_cycle, memory_path, exchange
):
    exchange.get_open_positions.side_effect = ExchangeCriticalError("keys revoked")

    with pytest.raises(ExchangeCriticalError):
        await run_cycle(change_in_setup=LOCK)

    assert read_memory(memory_path) == LOCK


@pytest.mark.parametrize(
    "booked_memory",
    [{"moment": object()}, {1: "a", "b": 2}],
    ids=["not-json", "keys-that-do-not-sort"],
)
async def test_a_memory_that_cannot_be_compared_logs_an_error_and_the_cycle_goes_on(
    run_cycle, memory_path, caplog, booked_memory
):
    write_memory(memory_path, LOCK)

    with caplog.at_level(logging.INFO):
        await run_cycle(booked=booked_memory)

    assert read_memory(memory_path) == LOCK
    errors = messages_at(caplog, logging.ERROR)
    assert len(errors) == 1
    assert str(memory_path) in errors[0]


async def test_a_memory_that_cannot_be_compared_never_replaces_the_cycles_error(
    run_cycle, memory_path, exchange
):
    exchange.get_open_positions.side_effect = ExchangeCriticalError("keys revoked")

    with pytest.raises(ExchangeCriticalError, match="keys revoked"):
        await run_cycle(change_in_setup={"moment": object()})

    assert not memory_path.exists()


async def test_a_write_that_fails_logs_an_error_and_the_cycle_goes_on(
    run_cycle, tmp_path, caplog
):
    blocker = tmp_path / ".rtlab"
    blocker.write_text("a file where the folder belongs")
    memory_file = blocker / "bot.memory.json"

    with caplog.at_level(logging.INFO):
        await run_cycle(booked=LOCK, memory_file=memory_file)

    errors = messages_at(caplog, logging.ERROR)
    assert len(errors) == 1
    assert str(memory_file) in errors[0]
