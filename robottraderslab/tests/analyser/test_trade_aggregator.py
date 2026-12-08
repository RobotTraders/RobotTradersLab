import logging
from typing import Any, get_args

import numpy as np
import pandas as pd
import pytest

from robottraderslab.analyser import create_trade_aggregation
from robottraderslab.analyser.accounting_methods import AccountingMethodChoice
from robottraderslab.analyser.analysis_inputs import TRADE_COLUMNS
from robottraderslab.analyser.trade_aggregator import TradeAggregator
from robottraderslab.backtester.simulator.fill_recorder import FillType

BTC = "BTC/USDT:USDT"
ETH = "ETH/USDT:USDT"
DAY = pd.Timedelta(days=1)
START = pd.Timestamp("2024-01-01 10:00")
ONE_PROFILE = ({"symbol": BTC, "timeframe": "1h"},)
TWO_PROFILES = (
    {"symbol": BTC, "timeframe": "1h"},
    {"symbol": BTC, "timeframe": "4h"},
)
FOUR_PROFILES = TWO_PROFILES + (
    {"symbol": ETH, "timeframe": "1h"},
    {"symbol": ETH, "timeframe": "4h"},
)
SPOT = "BTC/USDT"
SPOT_PROFILES = (
    {"symbol": SPOT, "timeframe": "1h"},
    {"symbol": SPOT, "timeframe": "4h"},
)
OPENING_FILL_TYPES = (
    "enter_long",
    "enter_short",
    "add_to_long",
    "add_to_short",
    "spot_buy",
)
CLOSING_PAIRS = [
    ("enter_long", "exit_long"),
    ("enter_long", "reduce_long"),
    ("enter_long", "liquidate_long"),
    ("enter_short", "exit_short"),
    ("enter_short", "reduce_short"),
    ("enter_short", "liquidate_short"),
    ("spot_buy", "spot_sell"),
]


class TestFullExit:
    def test_a_long_round_trip_closes_one_trade(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 2.0, 100.0, fee=0.2, reason="in", tag="a"),
                _fill(1, "exit_long", 2.0, 110.0, fee=0.22, reason="out"),
            ]
        )

        closed = aggregator.trades.iloc[0]
        assert len(aggregator.trades) == 1
        assert aggregator.open_trades.empty
        assert closed["entry_time"] == START
        assert closed["exit_time"] == START + DAY
        assert closed["net_quantity"] == 2.0
        assert closed["gross_pnl"] == pytest.approx(20.0)
        assert closed["net_pnl"] == pytest.approx(20.0 - 0.2 - 0.22)
        assert closed["entry_reason"] == "in"
        assert closed["exit_reason"] == "out"
        assert closed["tag"] == "a"

    def test_a_short_round_trip_earns_on_a_falling_price(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_short", 2.0, 100.0, side="short"),
                _fill(1, "exit_short", 2.0, 90.0, side="short"),
            ]
        )

        assert aggregator.trades.iloc[0]["gross_pnl"] == pytest.approx(20.0)

    def test_net_pnl_and_its_share_use_the_rates_of_both_legs(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0, fee=1.0, rate=2.0),
                _fill(1, "exit_long", 1.0, 110.0, fee=2.0, rate=3.0),
            ]
        )

        closed = aggregator.trades.iloc[0]
        assert closed["gross_pnl"] == pytest.approx(10.0 * 3.0)
        assert closed["net_pnl"] == pytest.approx(30.0 - 1.0 - 2.0)
        assert closed["net_pnl_pct"] == pytest.approx(27.0 / (100.0 * 2.0))

    def test_a_liquidation_closes_the_whole_position_with_its_reason(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_short", 2.0, 100.0, side="short"),
                _fill(
                    1,
                    "liquidate_short",
                    2.0,
                    150.0,
                    fee=0.0,
                    side="short",
                    reason="liquidation",
                    order_kind=None,
                ),
            ]
        )

        closed = aggregator.trades.iloc[0]
        assert aggregator.open_trades.empty
        assert closed["exit_reason"] == "liquidation"
        assert closed["gross_pnl"] == pytest.approx(-100.0)

    def test_an_entry_without_an_exit_stays_open(self):
        aggregator = _aggregate([_fill(0, "enter_long", 2.0, 100.0)])

        assert aggregator.trades.empty
        assert aggregator.open_trades.iloc[0]["net_quantity"] == 2.0


class TestPartialExit:
    @pytest.fixture
    def entry_reduced_by_less_than_its_size(self) -> TradeAggregator:
        return _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0, fee=0.10, reason="in", tag="a"),
                _fill(1, "reduce_long", 0.4, 110.0, fee=0.05, reason="out"),
            ]
        )

    def test_only_the_matched_part_closes(self, entry_reduced_by_less_than_its_size):
        closed = entry_reduced_by_less_than_its_size.trades.iloc[0]

        assert len(entry_reduced_by_less_than_its_size.trades) == 1
        assert closed["net_quantity"] == pytest.approx(0.4)
        assert closed["gross_quantity"] == pytest.approx(0.4)
        assert closed["gross_pnl"] == pytest.approx(4.0)

    def test_the_closed_part_carries_its_share_of_the_entry_fee(
        self, entry_reduced_by_less_than_its_size
    ):
        closed = entry_reduced_by_less_than_its_size.trades.iloc[0]

        assert closed["entry_fee"] == pytest.approx(0.04)
        assert closed["exit_fee"] == pytest.approx(0.05)

    def test_the_rest_of_the_entry_stays_open_with_the_rest_of_its_fee(
        self, entry_reduced_by_less_than_its_size
    ):
        still_open = entry_reduced_by_less_than_its_size.open_trades.iloc[0]

        assert len(entry_reduced_by_less_than_its_size.open_trades) == 1
        assert still_open["net_quantity"] == pytest.approx(0.6)
        assert still_open["gross_quantity"] == pytest.approx(0.6)
        assert still_open["entry_fee"] == pytest.approx(0.06)
        assert still_open["exit_time"] is None

    @pytest.mark.parametrize("table", ["trades", "open_trades"])
    def test_both_parts_keep_the_entry_details(
        self, entry_reduced_by_less_than_its_size, table
    ):
        part = getattr(entry_reduced_by_less_than_its_size, table).iloc[0]

        assert part["entry_time"] == START
        assert part["entry_price"] == 100.0
        assert part["entry_reason"] == "in"
        assert part["tag"] == "a"

    def test_the_gross_quantity_is_split_in_the_same_share_as_the_net(self):
        aggregator = _aggregate(
            [
                _fill(0, "spot_buy", 0.999, 100.0, symbol="BTC/USDT")
                | {"gross_quantity": 1.0},
                _fill(1, "spot_sell", 0.333, 110.0, symbol="BTC/USDT"),
            ]
        )

        closed = aggregator.trades.iloc[0]
        still_open = aggregator.open_trades.iloc[0]
        assert closed["gross_quantity"] == pytest.approx(1.0 / 3)
        assert still_open["gross_quantity"] == pytest.approx(2.0 / 3)
        assert still_open["net_quantity"] == pytest.approx(0.666)

    def test_a_partial_exit_converts_its_pnl_at_the_exit_rate(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0, fee=0.0, rate=1.0),
                _fill(1, "reduce_long", 0.5, 110.0, fee=0.0, rate=2.0),
            ]
        )

        assert aggregator.trades.iloc[0]["gross_pnl"] == pytest.approx(5.0 * 2.0)

    def test_a_later_exit_closes_the_rest(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0, fee=0.10),
                _fill(1, "reduce_long", 0.4, 110.0),
                _fill(2, "exit_long", 0.6, 120.0),
            ]
        )

        assert aggregator.open_trades.empty
        assert sorted(aggregator.trades["net_quantity"]) == pytest.approx([0.4, 0.6])
        assert sorted(aggregator.trades["entry_fee"]) == pytest.approx([0.04, 0.06])
        assert aggregator.trades["gross_pnl"].sum() == pytest.approx(4.0 + 12.0)

    def test_an_exit_spanning_two_entries_splits_only_the_last_one(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 0.5, 100.0),
                _fill(1, "add_to_long", 0.6, 102.0),
                _fill(2, "reduce_long", 0.8, 110.0),
            ]
        )

        assert sorted(aggregator.trades["net_quantity"]) == pytest.approx([0.3, 0.5])
        assert aggregator.open_trades.iloc[0]["net_quantity"] == pytest.approx(0.3)
        assert aggregator.open_trades.iloc[0]["entry_price"] == 102.0

    def test_the_exit_fee_is_shared_across_the_entries_it_closes(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 0.5, 100.0),
                _fill(1, "add_to_long", 0.5, 102.0),
                _fill(2, "exit_long", 1.0, 110.0, fee=0.20),
            ]
        )

        assert list(aggregator.trades["exit_fee"]) == pytest.approx([0.10, 0.10])


class TestAccountingOrder:
    @pytest.fixture
    def two_entries_and_one_exit(self) -> list[dict[str, Any]]:
        return [
            _fill(0, "enter_long", 1.0, 100.0),
            _fill(1, "add_to_long", 1.0, 200.0),
            _fill(2, "reduce_long", 1.0, 300.0),
        ]

    def test_fifo_closes_the_oldest_entry(self, two_entries_and_one_exit):
        aggregator = _aggregate(
            two_entries_and_one_exit, accounting_method=AccountingMethodChoice.FIFO
        )

        assert aggregator.trades.iloc[0]["entry_price"] == 100.0
        assert aggregator.open_trades.iloc[0]["entry_price"] == 200.0

    def test_lifo_closes_the_newest_entry(self, two_entries_and_one_exit):
        aggregator = _aggregate(
            two_entries_and_one_exit, accounting_method=AccountingMethodChoice.LIFO
        )

        assert aggregator.trades.iloc[0]["entry_price"] == 200.0
        assert aggregator.open_trades.iloc[0]["entry_price"] == 100.0

    def test_lifo_keeps_closing_the_newest_entry_exit_after_exit(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0),
                _fill(1, "add_to_long", 1.0, 200.0),
                _fill(2, "add_to_long", 1.0, 300.0),
                _fill(3, "reduce_long", 1.0, 400.0),
                _fill(4, "reduce_long", 1.0, 400.0),
            ],
            accounting_method=AccountingMethodChoice.LIFO,
        )

        assert sorted(aggregator.trades["entry_price"]) == [200.0, 300.0]
        assert aggregator.open_trades.iloc[0]["entry_price"] == 100.0

    def test_lifo_closes_one_of_two_identical_entries_and_leaves_the_other_open(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0),
                _fill(0, "add_to_long", 1.0, 100.0),
                _fill(1, "reduce_long", 1.0, 110.0),
            ],
            accounting_method=AccountingMethodChoice.LIFO,
        )

        still_open = aggregator.open_trades.iloc[0]
        assert len(aggregator.trades) == 1
        assert still_open["exit_time"] is None
        assert still_open["net_pnl"] == 0.0

    @pytest.mark.parametrize(
        ("accounting_method", "closed_entry_price"),
        [(AccountingMethodChoice.FIFO, 100.0), (AccountingMethodChoice.LIFO, 200.0)],
    )
    def test_the_method_orders_the_entries_of_the_exiting_profile_alone(
        self, accounting_method, closed_entry_price
    ):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 150.0, tag="4h"),
                _fill(1, "add_to_long", 1.0, 100.0, tag="1h"),
                _fill(2, "add_to_long", 1.0, 200.0, tag="1h"),
                _fill(3, "add_to_long", 1.0, 250.0, tag="4h"),
                _fill(4, "reduce_long", 1.0, 300.0, tag="1h"),
            ],
            TWO_PROFILES,
            accounting_method,
        )

        assert aggregator.trades.iloc[0]["entry_price"] == closed_entry_price


class TestOppositeFillBeyondTheOpenEntries:
    def test_an_exit_with_nothing_open_opens_the_other_side(self, caplog):
        with caplog.at_level(logging.WARNING):
            aggregator = _aggregate([_fill(0, "exit_long", 1.0, 100.0)])

        assert aggregator.trades.empty
        assert aggregator.open_trades.iloc[0]["side"] == "short"
        assert caplog.text == ""

    def test_the_excess_over_the_open_entries_opens_the_other_side(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0),
                _fill(1, "exit_long", 1.5, 110.0, fee=0.3),
            ]
        )

        still_open = aggregator.open_trades.iloc[0]
        assert aggregator.trades.iloc[0]["net_quantity"] == 1.0
        assert still_open["side"] == "short"
        assert still_open["net_quantity"] == pytest.approx(0.5)
        assert still_open["entry_price"] == 110.0

    def test_the_fee_of_an_order_closing_and_opening_is_split_by_quantity(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0),
                _fill(1, "exit_long", 1.5, 110.0, fee=0.3),
            ]
        )

        assert aggregator.trades.iloc[0]["exit_fee"] == pytest.approx(0.2)
        assert aggregator.open_trades.iloc[0]["entry_fee"] == pytest.approx(0.1)

    def test_a_spot_sale_with_nothing_held_opens_nothing_and_is_reported(self, caplog):
        with caplog.at_level(logging.WARNING):
            aggregator = _aggregate(
                [_fill(0, "spot_sell", 1.0, 100.0, symbol="BTC/USDT")]
            )

        assert aggregator.open_trades.empty
        assert "BTC/USDT" in caplog.text
        assert [record.levelno for record in caplog.records] == [logging.WARNING]

    def test_the_entry_an_excess_opens_keeps_what_the_fee_shaved(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0),
                _fill(1, "exit_long", 3.0, 110.0, order_id="5")
                | {"gross_quantity": 3.1},
            ]
        )

        opened = aggregator.open_trades.iloc[0]
        assert opened["net_quantity"] == pytest.approx(2.0)
        assert opened["gross_quantity"] == pytest.approx(2.1)

    def test_a_spot_sale_left_out_leaves_the_shared_net_to_the_untagged_rule(self):
        aggregator = _aggregate(
            [
                _fill(0, "spot_buy", 2.0, 100.0, fee=0.0, symbol=SPOT, tag="1h"),
                _fill(1, "spot_buy", 1.0, 100.0, fee=0.0, symbol=SPOT, tag="4h"),
                _fill(2, "spot_sell", 1.5, 110.0, fee=0.0, symbol=SPOT, tag="4h"),
                _fill(
                    3,
                    "spot_sell",
                    1.5,
                    90.0,
                    fee=0.0,
                    symbol=SPOT,
                    order_kind="stop-loss",
                ),
            ],
            SPOT_PROFILES,
        )

        stopped = _of_profile(aggregator.trades, "1h").iloc[0]
        assert stopped["net_quantity"] == pytest.approx(1.5)
        assert aggregator.trades["net_pnl"].sum() == pytest.approx(10.0 - 15.0)

    def test_an_untagged_spot_sale_no_profile_owns_is_left_out_in_one_warning(
        self, caplog
    ):
        with caplog.at_level(logging.WARNING):
            aggregator = _aggregate(
                [
                    _fill(0, "spot_buy", 2.0, 100.0, symbol=SPOT, tag="1h"),
                    _fill(1, "spot_buy", 3.0, 100.0, symbol=SPOT, tag="4h"),
                    _fill(
                        2, "spot_sell", 4.0, 90.0, symbol=SPOT, order_kind="stop-loss"
                    ),
                ],
                SPOT_PROFILES,
            )

        assert aggregator.trades.empty
        assert [record.levelno for record in caplog.records] == [logging.WARNING]
        assert "the trade table leaves it out" in caplog.text
        assert f"{SPOT}: a spot sale of 4.0" in caplog.text

    def test_a_spot_sell_beyond_the_holding_is_left_out_and_reported(self, caplog):
        with caplog.at_level(logging.WARNING):
            aggregator = _aggregate(
                [
                    _fill(0, "spot_buy", 1.0, 100.0, symbol="BTC/USDT"),
                    _fill(1, "spot_sell", 1.5, 110.0, symbol="BTC/USDT"),
                ]
            )

        assert aggregator.trades.iloc[0]["net_quantity"] == 1.0
        assert aggregator.open_trades.empty
        assert "0.5" in caplog.text
        assert [record.levelno for record in caplog.records] == [logging.WARNING]

    def test_a_fully_matched_exit_reports_nothing(self, caplog):
        with caplog.at_level(logging.WARNING):
            _aggregate(
                [
                    _fill(0, "enter_long", 1.0, 100.0),
                    _fill(1, "exit_long", 1.0, 110.0),
                ]
            )

        assert caplog.text == ""

    def test_an_exit_two_entries_cover_between_them_leaves_nothing_behind(self, caplog):
        with caplog.at_level(logging.WARNING):
            aggregator = _aggregate(
                [
                    _fill(0, "enter_long", 0.02, 100.0),
                    _fill(1, "add_to_long", 0.04, 102.0),
                    _fill(2, "exit_long", 0.06, 110.0),
                ]
            )

        assert aggregator.open_trades.empty
        assert caplog.text == ""


class TestFillOfNoQuantity:
    def test_a_closing_fill_of_nothing_on_an_empty_book_leaves_the_next_round_trip(
        self,
    ):
        aggregator = _aggregate(
            [
                _fill(0, "exit_long", 0.0, 100.0),
                _fill(1, "enter_long", 1.0, 100.0),
                _fill(2, "exit_long", 1.0, 110.0),
            ]
        )

        assert len(aggregator.trades) == 1
        assert aggregator.open_trades.empty

    def test_a_buy_of_nothing_while_short_leaves_the_next_short_round_trip(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_short", 1.0, 100.0, side="short"),
                _fill(1, "exit_short", 0.0, 95.0, side="short"),
                _fill(2, "exit_short", 1.0, 90.0, side="short"),
                _fill(3, "enter_short", 1.0, 100.0, side="short"),
                _fill(4, "exit_short", 1.0, 90.0, side="short"),
            ]
        )

        assert len(aggregator.trades) == 2
        assert aggregator.open_trades.empty


class TestProfilesSharingASymbol:
    def test_the_exit_of_one_profile_never_closes_the_entry_of_another(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0, tag="1h"),
                _fill(1, "add_to_long", 1.0, 200.0, tag="4h"),
                _fill(2, "reduce_long", 1.0, 210.0, tag="4h"),
            ],
            TWO_PROFILES,
        )

        closed = aggregator.trades.iloc[0]
        still_open = aggregator.open_trades.iloc[0]
        assert closed["tag"] == "4h"
        assert closed["entry_price"] == 200.0
        assert still_open["tag"] == "1h"
        assert still_open["entry_price"] == 100.0

    def test_profiles_on_opposite_sides_each_close_their_own_trade(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 2.0, 100.0, tag="1h"),
                _fill(1, "reduce_long", 1.0, 105.0, tag="4h"),
                _fill(2, "add_to_long", 1.0, 95.0, tag="4h"),
                _fill(3, "exit_long", 2.0, 110.0, tag="1h"),
            ],
            TWO_PROFILES,
        )

        long_trade = _of_profile(aggregator.trades, "1h").iloc[0]
        short_trade = _of_profile(aggregator.trades, "4h").iloc[0]
        assert long_trade["gross_pnl"] == pytest.approx(20.0)
        assert short_trade["entry_price"] == 105.0
        assert short_trade["exit_price"] == 95.0
        assert short_trade["gross_pnl"] == pytest.approx(10.0)

    def test_a_profile_short_while_the_account_is_net_long_reports_a_short(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 2.0, 100.0, tag="1h"),
                _fill(1, "reduce_long", 1.0, 105.0, tag="4h"),
                _fill(2, "add_to_long", 1.0, 95.0, tag="4h"),
            ],
            TWO_PROFILES,
        )

        assert _of_profile(aggregator.trades, "4h").iloc[0]["side"] == "short"

    def test_open_positions_are_listed_per_profile(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 2.0, 100.0, tag="1h"),
                _fill(1, "reduce_long", 1.0, 105.0, tag="4h"),
            ],
            TWO_PROFILES,
        )

        open_sides = dict(
            zip(aggregator.open_trades["tag"], aggregator.open_trades["side"])
        )
        assert open_sides == {"1h": "long", "4h": "short"}

    def test_the_two_fills_of_one_order_open_one_entry(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0, tag="1h", order_id="1"),
                _fill(1, "exit_long", 1.0, 110.0, fee=0.1, tag="4h", order_id="2"),
                _fill(
                    1,
                    "enter_short",
                    2.0,
                    110.0,
                    fee=0.2,
                    side="short",
                    tag="4h",
                    order_id="2",
                ),
                _fill(
                    2, "exit_short", 3.0, 100.0, side="short", tag="4h", order_id="3"
                ),
            ],
            TWO_PROFILES,
        )

        short_trades = _of_profile(aggregator.trades, "4h")
        assert len(short_trades) == 1
        assert short_trades.iloc[0]["net_quantity"] == pytest.approx(3.0)
        assert short_trades.iloc[0]["entry_fee"] == pytest.approx(0.3)

    def test_the_two_fills_of_one_order_close_in_one_trade(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_short", 2.0, 100.0, side="short", tag="1h"),
                _fill(1, "reduce_short", 1.0, 95.0, side="short", tag="4h"),
                _fill(
                    2,
                    "exit_short",
                    1.0,
                    90.0,
                    fee=0.1,
                    side="short",
                    tag="1h",
                    order_id="7",
                ),
                _fill(2, "enter_long", 1.0, 90.0, fee=0.1, tag="1h", order_id="7"),
            ],
            TWO_PROFILES,
        )

        closed = _of_profile(aggregator.trades, "1h")
        assert len(closed) == 1
        assert closed.iloc[0]["net_quantity"] == pytest.approx(2.0)
        assert closed.iloc[0]["exit_fee"] == pytest.approx(0.2)

    def test_an_order_beyond_the_profile_entries_opens_the_rest_on_the_other_side(
        self,
    ):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0, tag="1h"),
                _fill(1, "add_to_long", 1.0, 100.0, tag="4h"),
                _fill(2, "exit_long", 2.0, 110.0, fee=0.2, tag="1h", order_id="9"),
                _fill(
                    2,
                    "enter_short",
                    1.0,
                    110.0,
                    fee=0.1,
                    side="short",
                    tag="1h",
                    order_id="9",
                ),
            ],
            TWO_PROFILES,
        )

        closed = _of_profile(aggregator.trades, "1h").iloc[0]
        opened = _of_profile(aggregator.open_trades, "1h").iloc[0]
        assert closed["net_quantity"] == pytest.approx(1.0)
        assert opened["side"] == "short"
        assert opened["net_quantity"] == pytest.approx(2.0)
        assert closed["exit_fee"] + opened["entry_fee"] == pytest.approx(0.3)
        assert opened["entry_fee"] == pytest.approx(0.2)

    def test_an_exit_sent_as_two_orders_closes_in_two_trades_summing_to_the_close(
        self,
    ):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0, fee=0.1, tag="1h", order_id="1"),
                _fill(1, "reduce_long", 0.2, 100.0, fee=0.0, tag="4h", order_id="2"),
                _fill(2, "exit_long", 0.8, 110.0, fee=0.08, tag="1h", order_id="3"),
                _fill(
                    2,
                    "enter_short",
                    0.2,
                    110.0,
                    fee=0.02,
                    side="short",
                    tag="1h",
                    order_id="4",
                ),
            ],
            TWO_PROFILES,
        )

        closes = _of_profile(aggregator.trades, "1h")
        assert len(closes) == 2
        assert closes["net_pnl"].sum() == pytest.approx(10.0 - 0.1 - 0.1)

    def test_a_market_one_profile_trades_matches_every_fill_whatever_its_tag(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0, tag="x"),
                _fill(1, "add_to_long", 1.0, 200.0, tag="y"),
                _fill(2, "reduce_long", 1.0, 300.0, tag="y"),
            ],
            ONE_PROFILE,
        )

        assert aggregator.trades.iloc[0]["entry_price"] == 100.0
        assert aggregator.trades.iloc[0]["tag"] == "x"


class TestUntaggedFillOnASharedSymbol:
    def test_a_protection_short_of_flat_closes_the_only_profile_holding_its_side(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 3.0, 100.0, tag="1h"),
                _fill(1, "reduce_long", 1.0, 100.0, tag="4h"),
                _fill(2, "reduce_long", 1.0, 90.0, order_kind="stop-loss"),
            ],
            TWO_PROFILES,
        )

        closed = aggregator.trades.iloc[0]
        assert closed["tag"] == "1h"
        assert closed["net_quantity"] == pytest.approx(1.0)
        assert _of_profile(aggregator.open_trades, "4h").iloc[0]["side"] == "short"

    def test_a_protection_short_of_flat_closes_the_profile_whose_exposure_it_equals(
        self,
    ):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0, tag="1h"),
                _fill(1, "add_to_long", 2.0, 100.0, tag="4h"),
                _fill(2, "reduce_long", 2.0, 90.0, order_kind="take-profit"),
            ],
            TWO_PROFILES,
        )

        closed = aggregator.trades.iloc[0]
        assert len(aggregator.trades) == 1
        assert closed["tag"] == "4h"
        assert closed["net_quantity"] == pytest.approx(2.0)

    def test_a_guard_the_user_named_is_still_read_as_a_protection(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 3.0, 100.0, tag="1h"),
                _fill(1, "reduce_long", 1.0, 100.0, tag="4h"),
                _fill(
                    2,
                    "reduce_long",
                    1.0,
                    90.0,
                    reason="my breakeven",
                    order_kind="stop-loss",
                ),
            ],
            TWO_PROFILES,
        )

        assert aggregator.trades.iloc[0]["tag"] == "1h"

    def test_a_fill_through_flat_closes_every_profile_at_its_price(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0, tag="1h"),
                _fill(1, "add_to_long", 2.0, 100.0, tag="4h"),
                _fill(
                    2,
                    "liquidate_long",
                    3.0,
                    80.0,
                    fee=0.3,
                    reason="liquidation",
                    order_kind=None,
                ),
            ],
            TWO_PROFILES,
        )

        closed = aggregator.trades.sort_values("tag")
        assert aggregator.open_trades.empty
        assert list(closed["tag"]) == ["1h", "4h"]
        assert list(closed["exit_price"]) == [80.0, 80.0]
        assert list(closed["net_quantity"]) == pytest.approx([1.0, 2.0])
        assert list(closed["exit_fee"]) == pytest.approx([0.1, 0.2])

    def test_a_protection_through_flat_closes_every_profile_not_its_side_alone(
        self,
    ):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 5.0, 100.0, tag="1h"),
                _fill(1, "reduce_long", 2.0, 100.0, tag="4h"),
                _fill(2, "exit_long", 4.0, 90.0, order_kind="stop-loss"),
            ],
            TWO_PROFILES,
        )

        closed = dict(zip(aggregator.trades["tag"], aggregator.trades["net_quantity"]))
        unowned = aggregator.open_trades.iloc[0]
        assert closed == pytest.approx({"1h": 5.0, "4h": 2.0})
        assert len(aggregator.open_trades) == 1
        assert pd.isna(unowned["tag"])
        assert unowned["side"] == "short"
        assert unowned["net_quantity"] == pytest.approx(1.0)

    def test_the_rest_of_a_fill_through_flat_stays_under_no_profile(self, caplog):
        with caplog.at_level(logging.WARNING):
            aggregator = _aggregate(
                [
                    _fill(0, "enter_long", 1.0, 100.0, tag="1h"),
                    _fill(1, "add_to_long", 2.0, 100.0, tag="4h"),
                    _fill(2, "exit_long", 4.0, 80.0, fee=0.4),
                ],
                TWO_PROFILES,
            )

        unowned = aggregator.open_trades.iloc[0]
        assert len(aggregator.trades) == 2
        assert pd.isna(unowned["tag"])
        assert unowned["side"] == "short"
        assert unowned["net_quantity"] == pytest.approx(1.0)
        assert unowned["entry_fee"] == pytest.approx(0.1)
        assert BTC in caplog.text

    def test_a_fill_through_flat_also_closes_what_no_profile_holds(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0, tag="1h"),
                _fill(1, "add_to_long", 1.0, 100.0),
                _fill(2, "exit_long", 2.0, 80.0, order_kind=None),
            ],
            TWO_PROFILES,
        )

        assert aggregator.open_trades.empty
        assert len(aggregator.trades) == 2

    def test_an_untagged_fill_no_profile_closed_stays_under_no_profile(self, caplog):
        with caplog.at_level(logging.WARNING):
            aggregator = _aggregate(
                [
                    _fill(0, "enter_long", 1.0, 100.0, tag="1h"),
                    _fill(1, "add_to_long", 2.0, 100.0, tag="4h"),
                    _fill(2, "reduce_long", 1.0, 90.0),
                ],
                TWO_PROFILES,
            )

        unowned = aggregator.open_trades[aggregator.open_trades["tag"].isna()]
        assert aggregator.trades.empty
        assert unowned.iloc[0]["side"] == "short"
        assert BTC in caplog.text


class TestPositionsAreKeptApart:
    def test_symbols_never_match_each_other(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0, symbol=BTC),
                _fill(1, "enter_long", 1.0, 10.0, symbol=ETH),
                _fill(2, "exit_long", 1.0, 11.0, symbol=ETH),
            ]
        )

        assert aggregator.trades.iloc[0]["symbol"] == ETH
        assert aggregator.open_trades.iloc[0]["symbol"] == BTC


class TestFillOrder:
    def test_fills_are_matched_in_time_order_whatever_their_row_order(self):
        aggregator = _aggregate(
            [
                _fill(2, "exit_long", 1.0, 120.0),
                _fill(0, "enter_long", 1.0, 100.0),
                _fill(1, "add_to_long", 1.0, 110.0),
            ]
        )

        assert aggregator.trades.iloc[0]["entry_price"] == 100.0

    def test_the_trade_table_lists_the_newest_entry_first(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0),
                _fill(1, "exit_long", 1.0, 110.0),
                _fill(2, "enter_long", 1.0, 100.0),
                _fill(3, "exit_long", 1.0, 110.0),
            ]
        )

        assert list(aggregator.trades["entry_time"]) == [START + 2 * DAY, START]

    def test_a_position_opened_added_to_and_reduced_inside_one_candle(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0),
                _fill(0, "add_to_long", 1.0, 101.0),
                _fill(0, "reduce_long", 1.0, 102.0),
            ]
        )

        assert aggregator.trades.iloc[0]["entry_price"] == 100.0
        assert aggregator.open_trades.iloc[0]["entry_price"] == 101.0

    def test_fills_sharing_a_timestamp_keep_their_recorded_order(self):
        symbols = [f"{name}/USDT:USDT" for name in ("UNI", "ADA", "DOGE", "DOT")]
        rows = []
        for symbol in symbols:
            rows.append(_fill(0, "enter_long", 10.0, 5.0, symbol=symbol))
            rows.append(_fill(0, "exit_long", 10.0, 5.2, symbol=symbol))

        aggregator = _aggregate(rows)

        assert len(aggregator.trades) == len(symbols)
        assert aggregator.open_trades.empty


class TestSpot:
    def test_a_buy_and_a_sell_make_one_long_trade(self):
        aggregator = _aggregate(
            [
                _fill(
                    0,
                    "spot_buy",
                    1.0,
                    40000.0,
                    symbol="BTC/USDT",
                    side="buy",
                    reason="buy",
                ),
                _fill(
                    1,
                    "spot_sell",
                    1.0,
                    42000.0,
                    symbol="BTC/USDT",
                    side="sell",
                    reason="sell",
                ),
            ]
        )

        closed = aggregator.trades.iloc[0]
        assert closed["side"] == "long"
        assert closed["gross_pnl"] == pytest.approx(2000.0)
        assert closed["entry_reason"] == "buy"
        assert closed["exit_reason"] == "sell"

    def test_selling_part_of_a_holding_leaves_the_rest_open(self):
        aggregator = _aggregate(
            [
                _fill(0, "spot_buy", 1.0, 40000.0, symbol="BTC/USDT"),
                _fill(1, "spot_sell", 0.25, 42000.0, symbol="BTC/USDT"),
            ]
        )

        assert aggregator.trades.iloc[0]["net_quantity"] == pytest.approx(0.25)
        assert aggregator.open_trades.iloc[0]["net_quantity"] == pytest.approx(0.75)


class TestQuantityIsConserved:
    """Random orders of four profiles on two symbols, crossing their own side."""

    @pytest.fixture(params=[AccountingMethodChoice.FIFO, AccountingMethodChoice.LIFO])
    def accounting_method(
        self, request: pytest.FixtureRequest
    ) -> AccountingMethodChoice:
        return request.param

    @pytest.fixture(params=range(20))
    def random_fills(self, request: pytest.FixtureRequest) -> list[dict[str, Any]]:
        rng = np.random.default_rng(request.param)
        rows = []
        for day in range(rng.integers(4, 30)):
            symbol = str(rng.choice([BTC, ETH]))
            fill_type = str(rng.choice(["enter_long", "enter_short"]))
            rows.append(
                _fill(
                    day,
                    fill_type,
                    float(rng.integers(1, 10)),
                    float(rng.uniform(90.0, 110.0)),
                    symbol=symbol,
                    tag=str(rng.choice(["1h", "4h"])),
                    order_id=str(day),
                )
            )
        return rows

    def test_every_profile_holds_open_what_its_fills_leave(
        self, random_fills, accounting_method
    ):
        aggregator = _aggregate(random_fills, FOUR_PROFILES, accounting_method)

        assert _open_by_profile(aggregator) == pytest.approx(
            _held_by_profile(random_fills)
        )

    def test_gross_pnl_of_the_closed_trades_matches_the_fills(
        self, random_fills, accounting_method
    ):
        closing_everything = random_fills + _closing_fills(random_fills)

        fully_closed = _aggregate(closing_everything, FOUR_PROFILES, accounting_method)

        assert fully_closed.open_trades.empty
        assert fully_closed.trades["gross_pnl"].sum() == pytest.approx(
            _cash_flow_of(_fills(closing_everything))
        )


class TestEveryFillTypeIsRouted:
    def test_every_fill_type_is_routed_below(self):
        routed = OPENING_FILL_TYPES + tuple(closing for _, closing in CLOSING_PAIRS)

        assert sorted(routed) == sorted(get_args(FillType.__value__))

    @pytest.mark.parametrize("fill_type", OPENING_FILL_TYPES)
    def test_a_fill_of_an_opening_type_opens_a_position(self, fill_type):
        aggregator = _aggregate([_fill(1, fill_type, 1.0, 110.0)])

        assert len(aggregator.open_trades) == 1
        assert aggregator.trades.empty

    @pytest.mark.parametrize(("entry_type", "fill_type"), CLOSING_PAIRS)
    def test_a_fill_of_a_closing_type_closes_its_entry(self, entry_type, fill_type):
        aggregator = _aggregate(
            [_fill(0, entry_type, 1.0, 100.0), _fill(1, fill_type, 1.0, 110.0)]
        )

        assert aggregator.open_trades.empty
        assert len(aggregator.trades) == 1


class TestNothingOpen:
    def test_the_open_table_keeps_the_trade_columns(self):
        aggregator = _aggregate(
            [
                _fill(0, "enter_long", 1.0, 100.0),
                _fill(1, "exit_long", 1.0, 110.0),
            ]
        )

        assert list(aggregator.open_trades.columns) == list(TRADE_COLUMNS)


class TestNoFills:
    def test_both_tables_come_back_empty(self):
        no_fills = _fills([_fill(0, "enter_long", 1.0, 1.0)]).iloc[0:0]

        aggregator = create_trade_aggregation(no_fills, ())

        assert aggregator.trades.empty
        assert aggregator.open_trades.empty


class TestFillsValidation:
    def test_missing_columns_are_named(self):
        with pytest.raises(ValueError, match="order_id"):
            TradeAggregator(pd.DataFrame({"symbol": [BTC]}), ())


def _aggregate(
    rows: list[dict[str, Any]],
    profiles: tuple[dict[str, Any], ...] = (),
    accounting_method: AccountingMethodChoice = AccountingMethodChoice.FIFO,
) -> TradeAggregator:
    return create_trade_aggregation(_fills(rows), profiles, accounting_method)


def _fills(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows).set_index("timestamp")


def _fill(
    day: int,
    fill_type: str,
    quantity: float,
    price: float,
    *,
    fee: float = 1.0,
    rate: float = 1.0,
    symbol: str = BTC,
    side: str = "long",
    reason: str | None = None,
    tag: str | None = None,
    order_id: str | None = None,
    order_kind: str | None = "market",
) -> dict[str, Any]:
    return {
        "timestamp": START + day * DAY,
        "symbol": symbol,
        "side": side,
        "gross_quantity": quantity,
        "net_quantity": quantity,
        "price": price,
        "fee": fee,
        "fill_type": fill_type,
        "reason": reason,
        "tag": tag,
        "rate": rate,
        "order_id": order_id,
        "order_kind": order_kind,
    }


def _of_profile(table: pd.DataFrame, tag: str) -> pd.DataFrame:
    return table[table["tag"] == tag]


def _open_by_profile(aggregator: TradeAggregator) -> dict[tuple[str, str], float]:
    still_open = aggregator.open_trades
    sign = np.where(still_open["side"] == "long", 1.0, -1.0)
    signed = pd.Series(sign * still_open["net_quantity"], index=still_open.index)
    held = signed.groupby([still_open["symbol"], still_open["tag"]]).sum()
    return held.round(9).to_dict()


def _held_by_profile(rows: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    fills = _fills(rows)
    held = _signed_quantities(fills).groupby([fills["symbol"], fills["tag"]]).sum()
    held = held.round(9)
    return held[held != 0.0].to_dict()


def _closing_fills(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        _fill(
            100,
            "enter_short" if held > 0 else "enter_long",
            abs(held),
            100.0,
            symbol=symbol,
            tag=tag,
        )
        for (symbol, tag), held in _held_by_profile(rows).items()
    ]


def _cash_flow_of(fills: pd.DataFrame) -> float:
    return float((-_signed_quantities(fills) * fills["price"]).sum())


def _signed_quantities(fills: pd.DataFrame) -> pd.Series:
    sign = np.where(fills["fill_type"] == "enter_long", 1.0, -1.0)
    return sign * fills["net_quantity"]
