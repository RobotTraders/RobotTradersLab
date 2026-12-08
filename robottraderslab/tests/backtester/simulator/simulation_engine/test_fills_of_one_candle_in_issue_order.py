from datetime import datetime
from itertools import count

import pytest

from robottraderslab.strategies import (
    BookKeeper,
    PositionSide,
    StrategyRequirements,
    TrackedPosition,
    TrackingId,
    profile_tag,
)
from robottraderslab_core.engine import execute_trading_actions
from robottraderslab_core.exchanges import BaseExchangeAction
from robottraderslab_core.strategies import AccountSnapshot, AccountSnapshots

_PRICE = 100.0
_QUANTITY = 0.001
_SINCE = datetime.min
_ALPHA_TAG = "1h-a"
_EXECUTION_COUNTER = "robottraderslab.backtester.simulator.order_models._execution_ids"
_ENTRY_NUMBER = 8
ALPHA = TrackingId("BTC/USDT:USDT@1h-a")


class TestTwoFillsOfOneCandleStraddlingAPowerOfTen:
    async def test_a_close_issued_before_the_reentry_clears_the_profile_first(
        self, sim, btc_usdt_perp, declared_account, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(_EXECUTION_COUNTER, count(_ENTRY_NUMBER))
        account = declared_account
        tracking = StrategyRequirements().tracker
        tracker = tracking.add(
            account,
            symbols={ALPHA: btc_usdt_perp},
            tags={ALPHA: profile_tag("1h", "a")},
        )
        await _book(
            account.long_entry(btc_usdt_perp, _QUANTITY).tag(_ALPHA_TAG).build()
        )
        sim.simulate_on_current_ohlcvs(btc_usdt_perp, close=_PRICE)

        await _book(
            account.long_exit(btc_usdt_perp, _QUANTITY, reduce_only=False).build(),
            account.long_entry(btc_usdt_perp, _QUANTITY).tag(_ALPHA_TAG).build(),
        )
        sim.simulate_on_current_ohlcvs(btc_usdt_perp, close=_PRICE)
        snapshot = AccountSnapshot(
            account_name=account.name,
            positions=sim.simulation_engine.open_positions,
            executions=sim.simulation_engine.get_executions_since(_SINCE),
            executions_declared=True,
        )
        tracking.refresh_all(AccountSnapshots({account.name: snapshot}))

        assert tracker.get(ALPHA) == TrackedPosition(PositionSide.LONG, _QUANTITY)


async def _book(*actions: BaseExchangeAction) -> None:
    bookkeeper = BookKeeper()
    for action in actions:
        bookkeeper.add(action)
    await execute_trading_actions(bookkeeper.list_actions())
