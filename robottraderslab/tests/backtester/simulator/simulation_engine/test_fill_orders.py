from datetime import datetime

import pandas as pd

from robottraderslab.exchanges import OrderSide, OrderType, StopLoss


class TestFillOrders:
    close = 100.0

    async def test_the_two_fills_of_a_crossing_order_carry_its_id(
        self, sim, btc_usdt_perp
    ):
        await sim.exchange.place_market_order(
            symbol=btc_usdt_perp, side=OrderSide.BUY, quantity=10.0
        )
        sim.simulate_on_current_ohlcvs(btc_usdt_perp, close=self.close)
        crossing = await sim.exchange.place_market_order(
            symbol=btc_usdt_perp, side=OrderSide.SELL, quantity=15.0
        )
        sim.simulate_on_current_ohlcvs(btc_usdt_perp, close=self.close)

        fills = sim.fill_recorder.get_fills()

        assert list(fills["fill_type"].iloc[1:]) == ["exit_long", "enter_short"]
        assert list(fills["order_id"].iloc[1:]) == [crossing.order_id] * 2
        assert list(fills["order_kind"].iloc[1:]) == [OrderType.MARKET] * 2

    async def test_a_fired_stop_fill_carries_the_stop_kind(self, sim, btc_usdt_perp):
        await sim.exchange.place_market_order(
            symbol=btc_usdt_perp,
            side=OrderSide.BUY,
            quantity=1.0,
            stop_loss=StopLoss(trigger_price=90.0, reason="my breakeven"),
        )
        sim.simulate_on_current_ohlcvs(btc_usdt_perp, close=self.close)
        sim.simulate_on_current_ohlcvs(btc_usdt_perp, low=85.0, close=95.0)

        fired = sim.fill_recorder.get_fills().iloc[-1]

        assert fired["reason"] == "my breakeven"
        assert fired["order_kind"] == OrderType.STOP_LOSS
        assert isinstance(fired["order_id"], str)

    async def test_a_fill_of_a_fired_trigger_carries_the_trigger_kind(
        self, sim, btc_usdt_perp
    ):
        sim.simulate_on_current_ohlcvs(btc_usdt_perp, close=self.close)
        await sim.exchange.place_market_order(
            symbol=btc_usdt_perp, side=OrderSide.BUY, quantity=1.0, trigger_price=120.0
        )
        sim.simulate_on_current_ohlcvs(
            btc_usdt_perp, low=110.0, high=130.0, close=125.0
        )

        fired = sim.fill_recorder.get_fills().iloc[-1]

        assert fired["fill_type"] == "enter_long"
        assert fired["order_kind"] == OrderType.TRIGGER
        assert sim.simulation_engine.get_executions_since(datetime.min)[-1].kind == (
            OrderType.TRIGGER
        )

    async def test_a_fired_trigger_closing_a_position_carries_the_trigger_kind(
        self, sim, btc_usdt_perp
    ):
        await sim.exchange.place_market_order(
            symbol=btc_usdt_perp, side=OrderSide.BUY, quantity=1.0
        )
        sim.simulate_on_current_ohlcvs(btc_usdt_perp, close=self.close)
        await sim.exchange.place_market_order(
            symbol=btc_usdt_perp, side=OrderSide.SELL, quantity=1.0, trigger_price=80.0
        )
        sim.simulate_on_current_ohlcvs(btc_usdt_perp, low=70.0, high=90.0, close=75.0)

        fired = sim.fill_recorder.get_fills().iloc[-1]

        assert fired["fill_type"] == "exit_long"
        assert fired["order_kind"] == OrderType.TRIGGER
        assert sim.simulation_engine.get_executions_since(datetime.min)[-1].kind == (
            OrderType.TRIGGER
        )

    async def test_a_liquidation_fill_carries_no_order(self, sim, btc_usdt_perp):
        sim.simulation_engine.set_symbol_leverage(btc_usdt_perp, 5.0)
        await sim.exchange.place_market_order(
            symbol=btc_usdt_perp, side=OrderSide.BUY, quantity=1.0
        )
        sim.simulate_on_current_ohlcvs(btc_usdt_perp, close=self.close)
        sim.simulate_on_current_ohlcvs(btc_usdt_perp, low=70.0, close=self.close)

        liquidated = sim.fill_recorder.get_fills().iloc[-1]

        assert liquidated["fill_type"] == "liquidate_long"
        assert pd.isna(liquidated["order_id"])
        assert pd.isna(liquidated["order_kind"])
