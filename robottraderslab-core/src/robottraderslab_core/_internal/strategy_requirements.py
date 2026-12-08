from typing import Any

from .account_requirements import AccountRequirements
from .ohlcv.ohlcv_requirements import OHLCVRequirements
from .tracker_requirements import TrackerRequirements


class StrategyRequirements:
    """What a strategy declares in `setup`.

    Attributes:
        ohlcv: The candles the strategy reads, per symbol and timeframe.
        account: The account state the strategy reads on every candle.
        tracker: The positions the strategy keeps per tracking id.
        memory: What the strategy keeps for the next live cycle, a dict of
            JSON values with string keys that the strategy fills in the same
            way in every mode. A live cycle of a bot that has a configuration
            file starts with what the previous one left in it; a backtest, a
            bot declared from text and a cycle whose stored memory is missing
            or unreadable start empty.
    """

    def __init__(self) -> None:
        self.ohlcv = OHLCVRequirements()
        self.memory: dict[str, Any] = {}
        self.account = AccountRequirements()
        self.tracker = TrackerRequirements(
            self.account._require_positions,
            self.account._require_executions,
        )
