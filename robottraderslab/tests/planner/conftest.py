from collections.abc import Callable
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from robottraderslab import Symbol
from robottraderslab.exchanges import PositionSide, PositionSnapshot
from robottraderslab.futures import FuturesAccount
from robottraderslab.strategies import StrategyRequirements
from robottraderslab_core.engine import read_instruments

BTC = Symbol.create("BTC/USDT:USDT")
ETH = Symbol.create("ETH/USDT:USDT")


@pytest.fixture
def venue(make_venue: Callable[..., Mock]) -> Mock:
    return make_venue()


@pytest.fixture
def account(venue: Mock) -> FuturesAccount:
    return FuturesAccount(venue)


@pytest.fixture
async def requirements(account: FuturesAccount) -> StrategyRequirements:
    requirements = StrategyRequirements()
    requirements.account.add(account, symbols=[BTC, ETH], positions=True)
    await read_instruments(requirements.account)
    return requirements


@pytest.fixture
def make_long_position() -> Callable[[Symbol, float], PositionSnapshot]:
    def long_position(symbol: Symbol, quantity: float) -> PositionSnapshot:
        return PositionSnapshot(
            symbol=symbol,
            side=PositionSide.LONG,
            quantity=quantity,
            average_entry_price=100.0,
            entry_time=datetime(2026, 1, 1, tzinfo=UTC),
            leverage=1.0,
            liquidation_price=1.0,
            stop_loss_price=None,
            take_profit_price=None,
        )

    return long_position
