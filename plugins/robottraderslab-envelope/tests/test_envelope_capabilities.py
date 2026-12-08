import asyncio
import logging

import pytest

from robottraderslab.exceptions import BotCriticalError
from robottraderslab.strategies import StrategyRequirements
from robottraderslab.strategies.futures import FuturesCapabilities
from robottraderslab_envelope import EnvelopeStrategy

_PROFILE = {
    "symbol": "BTC/USDT:USDT",
    "timeframe": "1d",
    "total_balance_ratio": 1.0,
    "average_type": "SMA",
    "average_period": 100,
    "envelopes": [0.05],
    "stop_loss_pct": 0.04,
}
_NOTICE = (
    "The exchange reserves margin on resting limit orders; the envelope keeps "
    "many of them open at once, so only the rungs covered by free margin will "
    "fill."
)


def test_limit_rungs_on_a_venue_locking_margin_for_resting_limits(
    make_strategy, mock_exchange, caplog
):
    mock_exchange.capabilities = FuturesCapabilities(
        reserves_margin_on_resting_limit_orders=True
    )
    strategy = make_strategy([_PROFILE], entry_order="limit")

    with caplog.at_level(logging.INFO):
        _set_up(strategy)

    assert caplog.messages.count(_NOTICE) == 1


def test_trigger_rungs_on_a_venue_locking_margin_for_resting_limits(
    make_strategy, mock_exchange, caplog
):
    mock_exchange.capabilities = FuturesCapabilities(
        reserves_margin_on_resting_limit_orders=True
    )
    strategy = make_strategy([_PROFILE], entry_order="trigger")

    with caplog.at_level(logging.INFO):
        _set_up(strategy)

    assert _NOTICE not in caplog.messages


def test_limit_rungs_on_a_venue_locking_no_margin_for_resting_limits(
    make_strategy, mock_exchange, caplog
):
    mock_exchange.capabilities = FuturesCapabilities(
        reserves_margin_on_resting_limit_orders=False
    )
    strategy = make_strategy([_PROFILE], entry_order="limit")

    with caplog.at_level(logging.INFO):
        _set_up(strategy)

    assert _NOTICE not in caplog.messages


def test_limit_entry_stops_on_a_venue_that_modifies_no_resting_order_in_place(
    make_strategy, mock_exchange
):
    mock_exchange.capabilities = FuturesCapabilities(
        modifies_resting_orders_in_place=False
    )
    strategy = make_strategy([_PROFILE])

    with pytest.raises(BotCriticalError, match='entry_order = "trigger"'):
        asyncio.run(strategy.setup(StrategyRequirements()))


def test_trigger_entry_runs_on_a_venue_that_modifies_no_resting_order_in_place(
    make_strategy, mock_exchange
):
    mock_exchange.capabilities = FuturesCapabilities(
        modifies_resting_orders_in_place=False
    )
    strategy = make_strategy([_PROFILE], entry_order="trigger")

    asyncio.run(strategy.setup(StrategyRequirements()))


def test_limit_entry_runs_on_a_venue_that_modifies_resting_orders_in_place(
    make_strategy, mock_exchange
):
    mock_exchange.capabilities = FuturesCapabilities(
        modifies_resting_orders_in_place=True
    )
    strategy = make_strategy([_PROFILE], entry_order="limit")

    asyncio.run(strategy.setup(StrategyRequirements()))


def test_trigger_entry_stops_on_a_venue_that_labels_no_trigger_fill(
    make_strategy, mock_exchange
):
    mock_exchange.capabilities = FuturesCapabilities(labels_trigger_fills=False)
    strategy = make_strategy([_PROFILE], entry_order="trigger")

    with pytest.raises(
        BotCriticalError, match="account 'test'.*entry_order = \"limit\""
    ):
        asyncio.run(strategy.setup(StrategyRequirements()))


def test_limit_entry_runs_on_a_venue_that_labels_no_trigger_fill(
    make_strategy, mock_exchange
):
    mock_exchange.capabilities = FuturesCapabilities(labels_trigger_fills=False)
    strategy = make_strategy([_PROFILE], entry_order="limit")

    asyncio.run(strategy.setup(StrategyRequirements()))


def _set_up(strategy: EnvelopeStrategy) -> None:
    asyncio.run(strategy.setup(StrategyRequirements()))
