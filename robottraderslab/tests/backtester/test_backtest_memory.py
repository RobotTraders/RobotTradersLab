import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from robottraderslab import Symbol, TimeFrame
from robottraderslab.backtester import run_backtest
from robottraderslab.bootstrap import BotConfig
from robottraderslab.strategies import (
    AccountSnapshots,
    BookKeeper,
    OHLCVs,
    StrategyProtocol,
    StrategyRequirements,
)

BTC = Symbol.create("BTC/USDT:USDT")
SEEN_IN_SETUP: list[dict[str, Any]] = []
STORED = '{"version": 1, "memory": {"reentry": {"BTC/USDT:USDT": {"long": {}}}}}'

_THIS_MODULE = sys.modules[__name__]
_BOT_TOML = """\
[backtest]
initial_balance = { USDT = 10000.0 }
maker_fee_rate = 0.001
taker_fee_rate = 0.002
start_date = "2024-01-01"
end_date = "2024-01-10"

[backtest.ohlcv_provider]
ohlcv_provider = "mock"

[strategy]
strategy_class = "test_backtest_memory.RememberingStrategy"
"""


class RememberingStrategy(StrategyProtocol):
    """A strategy that records the memory its setup is handed and changes it."""

    market_type = "futures"

    def __init__(self, **settings: Any) -> None:
        pass

    def book_trading_actions(
        self,
        ohlcvs: OHLCVs,
        account_snapshots: AccountSnapshots,
        timestamp: datetime,
        bookkeeper: BookKeeper,
        triggered_timeframes: list[TimeFrame],
    ) -> None:
        """Book nothing."""

    def generate_trading_signals(self, ohlcvs: OHLCVs) -> None:
        """Compute no signal."""

    async def setup(self, requirements: StrategyRequirements) -> None:
        SEEN_IN_SETUP.append(dict(requirements.memory))
        requirements.memory["reentry"] = {"changed": True}
        requirements.ohlcv.add(BTC, "1d", 5)


@pytest.fixture(autouse=True)
def _register_test_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "test_backtest_memory", _THIS_MODULE)
    SEEN_IN_SETUP.clear()


@pytest.fixture
def live_bot_folder(tmp_path: Path) -> Path:
    """A bot folder whose `.rtlab` holds the memory a live run left."""
    (tmp_path / "bot.toml").write_text(_BOT_TOML)
    (tmp_path / ".rtlab").mkdir()
    (tmp_path / ".rtlab" / "bot.memory.json").write_text(STORED)
    return tmp_path


def test_a_backtest_in_a_live_bots_folder_is_handed_an_empty_memory(live_bot_folder):
    run_backtest(BotConfig.from_folder(live_bot_folder))

    assert SEEN_IN_SETUP == [{}]


def test_a_backtest_in_a_live_bots_folder_leaves_its_memory_file_as_it_is(
    live_bot_folder,
):
    run_backtest(BotConfig.from_folder(live_bot_folder))

    memory_file = live_bot_folder / ".rtlab" / "bot.memory.json"
    assert memory_file.read_text() == STORED


def test_a_backtest_creates_no_memory_file(tmp_path):
    (tmp_path / "bot.toml").write_text(_BOT_TOML)

    run_backtest(BotConfig.from_folder(tmp_path))

    assert not (tmp_path / ".rtlab" / "bot.memory.json").exists()
