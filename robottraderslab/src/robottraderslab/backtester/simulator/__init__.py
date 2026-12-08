from typing import Any

from robottraderslab_core.engine import DEFAULT_FEE_MODE, FeeMode
from robottraderslab_core.exchanges import Currency
from robottraderslab_core.ohlcv import OHLCVRow, OHLCVsBySymbol

from .base_simulation_engine import BaseSimulationEngine
from .currency_converter import CurrencyConverter, MissingConversionRateError
from .equity_snapshot import EquitySnapshot
from .fees import FeeModel, FeeRates, fee_model_for
from .fill_recorder import CacheFillRecorder, FillRecorder
from .futures_simulated_exchange import SimulatedFuturesExchange
from .futures_simulation_engine import FuturesSimulationEngine
from .order_models import (
    ExitOrder,
    LimitOrder,
    MarketOrder,
    StopLossOrder,
    TakeProfitOrder,
    fill_kind,
    reported_reason,
)
from .simulated_position import SimulatedPosition


def create_simulator(
    *,
    initial_balance: dict[Currency, float],
    maker_fee_rate: float,
    taker_fee_rate: float,
    fee_mode: FeeMode = DEFAULT_FEE_MODE,
    **_kwargs: Any,
) -> SimulatedFuturesExchange:
    """Create the futures simulated exchange for backtesting.

    This is the entry point callable for the exchange plugin system; its
    named parameters are the settings the simulator takes.
    """
    return SimulatedFuturesExchange.create_from_settings(
        initial_balance=initial_balance,
        maker_fee_rate=maker_fee_rate,
        taker_fee_rate=taker_fee_rate,
        fee_mode=fee_mode,
    )


__all__ = [
    "BaseSimulationEngine",
    "CacheFillRecorder",
    "CurrencyConverter",
    "EquitySnapshot",
    "ExitOrder",
    "FeeModel",
    "FeeRates",
    "FillRecorder",
    "FuturesSimulationEngine",
    "LimitOrder",
    "MarketOrder",
    "MissingConversionRateError",
    "OHLCVRow",
    "OHLCVsBySymbol",
    "SimulatedFuturesExchange",
    "SimulatedPosition",
    "StopLossOrder",
    "TakeProfitOrder",
    "create_simulator",
    "fee_model_for",
    "fill_kind",
    "reported_reason",
]
