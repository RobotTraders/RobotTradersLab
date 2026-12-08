from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
from typing import Any

from robottraderslab import Symbol
from robottraderslab.backtester.backtester import Backtester
from robottraderslab.backtester.simulator import SimulatedFuturesExchange
from robottraderslab.exchanges import OHLCVProviderProtocol
from robottraderslab.strategies import (
    PositionSide,
    StrategyProtocol,
    TradingMode,
    TradingSystem,
)
from robottraderslab.strategies.futures import FuturesAccount
from robottraderslab_envelope import EnvelopeStrategy

SERIES_START = datetime(2024, 1, 1, tzinfo=timezone.utc)
WARM_UP_CANDLES = 10
EARLIEST_EXECUTION = datetime.min.replace(tzinfo=timezone.utc)
TIMEFRAME = "1h"
ENVELOPE = 0.05
LEVERAGE = 5.0

type Candle = tuple[float, float, float, float]


def create_exchange[E: SimulatedFuturesExchange](kind: type[E]) -> E:
    return kind.create_from_settings(
        initial_balance={"USDT": 10_000.0},
        maker_fee_rate=0.0,
        taker_fee_rate=0.0,
        fee_mode="cost",
    )


def create_envelope[S: EnvelopeStrategy](
    kind: type[S],
    exchange: SimulatedFuturesExchange,
    profile: dict[str, Any],
    entry_order: str,
    config_dir: Path = Path("bot-config-dir"),
    trading_mode: TradingMode = TradingMode.BACKTEST,
    **strategy_kwargs: Any,
) -> S:
    return kind(
        account=FuturesAccount(exchange=exchange),
        trading_system=TradingSystem(trading_mode=trading_mode),
        config_dir=config_dir,
        profiles=[profile],
        entry_order=entry_order,
        **strategy_kwargs,
    )


def make_profile(symbol: Symbol) -> dict[str, Any]:
    return {
        "symbol": str(symbol),
        "timeframe": TIMEFRAME,
        "average_type": "SMA",
        "average_period": 3,
        "envelopes": [ENVELOPE],
        "stop_loss_pct": 0.04,
        "total_balance_ratio": 0.3,
        "leverage": LEVERAGE,
        "margin_mode": "isolated",
    }


def crossing_columns(symbol: Symbol) -> dict[PositionSide, str]:
    return {
        side: f"{symbol}_last_cross_{side.value}"
        for side in (PositionSide.LONG, PositionSide.SHORT)
    }


def create_backtester(
    strategy: StrategyProtocol,
    exchange: SimulatedFuturesExchange,
    provider: OHLCVProviderProtocol,
    start_date: str,
    end_date: str,
) -> Backtester:
    return Backtester(
        strategy,
        exchange.simulation_engine,
        provider,
        exchange.fill_recorder,
        start_date,
        end_date,
    )


def csv_of(candles: Iterable[Candle]) -> StringIO:
    rows = ["date,open,high,low,close,volume"]
    for hour, (open_, high, low, close) in enumerate(candles):
        moment = SERIES_START + timedelta(hours=hour)
        rows.append(
            f"{moment:%Y-%m-%d %H:%M:%S}+0000,{open_},{high},{low},{close},1000"
        )
    return StringIO("\n".join(rows) + "\n")
