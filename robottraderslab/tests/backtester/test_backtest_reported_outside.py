import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from robottraderslab import Symbol, TimeFrame
from robottraderslab.backtester import run_backtest
from robottraderslab.bootstrap import BotConfig
from robottraderslab.futures import FuturesAccount
from robottraderslab.strategies import (
    AccountSnapshots,
    BookKeeper,
    OHLCVs,
    StrategyProtocol,
    StrategyRequirements,
    TrackingId,
    profile_tag,
)

BTC = Symbol.create("BTC/USDT:USDT")
ALPHA = TrackingId("BTC/USDT:USDT@1d#alpha")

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
strategy_class = "test_backtest_reported_outside.BuyingOutsideItsProfile"
"""


class BuyingOutsideItsProfile(StrategyProtocol):
    """A strategy tracking one profile that buys once under no profile's tag."""

    market_type = "futures"

    def __init__(self, *, account: FuturesAccount, **settings: Any) -> None:
        self._account = account
        self._bought = False

    def book_trading_actions(
        self,
        ohlcvs: OHLCVs,
        account_snapshots: AccountSnapshots,
        timestamp: datetime,
        bookkeeper: BookKeeper,
        triggered_timeframes: list[TimeFrame],
    ) -> None:
        """Buy once, carrying no profile's tag."""
        if not self._bought:
            bookkeeper.add(self._account.long_entry(BTC, 0.01).build())
            self._bought = True

    def generate_trading_signals(self, ohlcvs: OHLCVs) -> None:
        """Compute no signal."""

    async def setup(self, requirements: StrategyRequirements) -> None:
        requirements.ohlcv.add(BTC, "1d", 5)
        requirements.account.add(self._account, symbols=[BTC])
        requirements.tracker.add(
            account=self._account,
            symbols={ALPHA: BTC},
            tags={ALPHA: profile_tag("1d", "alpha")},
        )


@pytest.fixture(autouse=True)
def _register_test_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "test_backtest_reported_outside", _THIS_MODULE)


@pytest.fixture
def bot_folder(tmp_path: Path) -> Path:
    (tmp_path / "bot.toml").write_text(_BOT_TOML)
    return tmp_path


def test_a_backtest_reports_a_quantity_outside_and_writes_no_report_file(
    bot_folder, caplog
):
    with caplog.at_level(logging.INFO):
        run_backtest(BotConfig.from_folder(bot_folder))

    assert [
        record.levelname
        for record in caplog.records
        if "was opened by an order this strategy did not place" in record.getMessage()
    ] == ["ERROR"]
    assert not (bot_folder / ".rtlab" / "bot.reported.json").exists()
