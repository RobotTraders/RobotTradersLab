import logging
from collections.abc import Callable
from unittest.mock import AsyncMock, Mock, call

import pytest

from robottraderslab import Symbol
from robottraderslab.exceptions import (
    ExchangeRecoverableError,
    ExchangeTransientError,
    InsufficientMarginError,
)
from robottraderslab.exchanges import (
    FuturesExchangeBase,
    FuturesExchangeProtocol,
    OrderFill,
    OrderProtocol,
    OrderRequest,
    OrderSide,
    PlacedOrder,
    TimeInForce,
)
from robottraderslab.futures import FuturesAccount, OrderModification
from robottraderslab_core.exchanges import retry_on_transient
from robottraderslab_core.futures import (
    FuturesLimitOrderAction,
    FuturesMarketOrderAction,
    place_in_order,
)

BTC_USDT = Symbol.create("BTC/USDT:USDT")


@pytest.fixture
def limit_order() -> FuturesLimitOrderAction:
    return FuturesLimitOrderAction(
        exchange=Mock(spec=FuturesExchangeProtocol),
        symbol=BTC_USDT,
        side=OrderSide.BUY,
        quantity=1.0,
        price=50000.0,
        on_filled=AsyncMock(spec=_on_filled),
    )


@pytest.fixture
def market_order() -> FuturesMarketOrderAction:
    return FuturesMarketOrderAction(
        exchange=Mock(spec=FuturesExchangeProtocol),
        symbol=BTC_USDT,
        side=OrderSide.SELL,
        quantity=2.0,
    )


class TestBatchAction:
    @pytest.fixture(autouse=True)
    async def _setup(
        self,
        limit_order: FuturesLimitOrderAction,
        market_order: FuturesMarketOrderAction,
        make_venue: Callable[..., Mock],
    ) -> None:
        self.exchange = make_venue()
        self.account = FuturesAccount(self.exchange, name="test")
        await self.account._read_instruments([BTC_USDT])
        self.limit_order = limit_order
        self.market_order = market_order
        self.batch = self.account.place_orders([limit_order, market_order])

    async def test_each_order_travels_with_its_time_in_force(self):
        self.exchange.place_orders = AsyncMock(
            spec=FuturesExchangeProtocol.place_orders,
            return_value=[PlacedOrder(order_id="1"), PlacedOrder(order_id="2")],
        )
        post_only = FuturesLimitOrderAction(
            exchange=self.exchange,
            symbol=BTC_USDT,
            side=OrderSide.BUY,
            quantity=1.0,
            price=50000.0,
            time_in_force=TimeInForce.POST_ONLY,
        )
        batch = self.account.place_orders([post_only, self.market_order])

        await batch.execute()

        (requests,) = self.exchange.place_orders.await_args.args
        assert [r.time_in_force for r in requests] == [
            TimeInForce.POST_ONLY,
            TimeInForce.GTC,
        ]

    async def test_each_order_travels_with_its_venue_params(self):
        self.exchange.place_orders = AsyncMock(
            spec=FuturesExchangeProtocol.place_orders,
            return_value=[PlacedOrder(order_id="1"), PlacedOrder(order_id="2")],
        )
        with_params = FuturesLimitOrderAction(
            exchange=self.exchange,
            symbol=BTC_USDT,
            side=OrderSide.BUY,
            quantity=1.0,
            price=50000.0,
            params={"bitget": {"venueOnly": "99"}},
        )
        batch = self.account.place_orders([with_params, self.market_order])

        await batch.execute()

        (requests,) = self.exchange.place_orders.await_args.args
        assert [r.params for r in requests] == [{"bitget": {"venueOnly": "99"}}, {}]

    async def test_orders_travel_as_one_request(self):
        self.exchange.place_orders = AsyncMock(
            spec=FuturesExchangeProtocol.place_orders,
            return_value=[PlacedOrder(order_id="1"), PlacedOrder(order_id="2")],
        )

        await self.batch.execute()

        (requests,) = self.exchange.place_orders.await_args.args
        assert [r.limit_price for r in requests] == [50000.0, None]
        assert [r.quantity for r in requests] == [1.0, 2.0]
        assert [r.client_order_id for r in requests] == [
            self.limit_order.client_order_id,
            self.market_order.client_order_id,
        ]

    async def test_each_order_keeps_its_own_follow_up(self):
        self.exchange.place_orders = AsyncMock(
            spec=FuturesExchangeProtocol.place_orders,
            return_value=[PlacedOrder(order_id="1"), PlacedOrder(order_id="2")],
        )

        batch_result = await self.batch.execute()

        first, second = batch_result.orders
        assert first.placed_order.order_id == "1"
        assert first.on_filled is self.limit_order.on_filled
        assert second.on_filled is None
        assert first.placement.kind == "limit"
        assert second.placement.kind == "market"

    async def test_each_placement_carries_its_orders_reason(self):
        reasoned = FuturesMarketOrderAction(
            exchange=self.exchange,
            symbol=BTC_USDT,
            side=OrderSide.SELL,
            quantity=2.0,
            reason="impulse long exit",
        )
        batch = self.account.place_orders([self.limit_order, reasoned])
        self.exchange.place_orders = AsyncMock(
            spec=FuturesExchangeProtocol.place_orders,
            return_value=[PlacedOrder(order_id="1"), PlacedOrder(order_id="2")],
        )

        batch_result = await batch.execute()

        first, second = batch_result.orders
        assert first.placement.reason is None
        assert second.placement.reason == "impulse long exit"

    async def test_a_denied_order_is_left_out_of_the_batch(self):
        denied = FuturesMarketOrderAction(
            exchange=self.exchange,
            symbol=BTC_USDT,
            side=OrderSide.SELL,
            quantity=0.4,
            denial="Order quantity 0.4 of BTC/USDT:USDT is under one quantity step",
        )
        batch = self.account.place_orders([self.limit_order, denied])
        self.exchange.place_orders = AsyncMock(
            spec=FuturesExchangeProtocol.place_orders,
            return_value=[PlacedOrder(order_id="1")],
        )

        action_result = await batch.execute()

        (requests,) = self.exchange.place_orders.await_args.args
        assert [request.client_order_id for request in requests] == [
            self.limit_order.client_order_id
        ]
        assert [outcome.placed_order.order_id for outcome in action_result.orders] == [
            "1"
        ]

    async def test_a_denied_order_is_reported(self, caplog):
        denied = FuturesMarketOrderAction(
            exchange=self.exchange,
            symbol=BTC_USDT,
            side=OrderSide.SELL,
            quantity=0.4,
            denial="Order quantity 0.4 of BTC/USDT:USDT is under one quantity step",
        )

        await self.account.place_orders([denied]).execute()

        assert (
            "Order left out of its batch (BTC/USDT:USDT): Order quantity 0.4 of "
            "BTC/USDT:USDT is under one quantity step"
        ) in caplog.text

    async def test_a_denied_exit_is_reported_once_however_often_the_batch_is_retried(
        self, caplog, logged_once
    ):
        denied = _a_denied_market_sell(self.exchange, tag="4h", is_exit=True)
        self.exchange.place_orders = AsyncMock(
            spec=FuturesExchangeProtocol.place_orders,
            side_effect=[
                ExchangeTransientError("timeout"),
                [PlacedOrder(order_id="1")],
            ],
        )
        batch = self.account.place_orders([denied, self.limit_order])

        with caplog.at_level(logging.INFO):
            await retry_on_transient(batch.execute, max_attempts=2, base_delay=0)

        assert logged_once("Exit refused").levelno == logging.ERROR

    async def test_a_denied_exit_is_an_error_naming_the_profile(self, caplog):
        denied = FuturesMarketOrderAction(
            exchange=self.exchange,
            symbol=BTC_USDT,
            side=OrderSide.SELL,
            quantity=0.4,
            tag="4h",
            is_exit=True,
            denial="Order quantity 0.4 of BTC/USDT:USDT is under one quantity step",
        )

        await self.account.place_orders([denied]).execute()

        (record,) = caplog.records
        assert record.levelno == logging.ERROR
        assert record.getMessage() == (
            "Exit refused, the strategy's position is not closed: BTC/USDT:USDT, "
            "profile BTC/USDT:USDT@4h, FuturesMarketOrderAction: Order quantity 0.4 "
            "of BTC/USDT:USDT is under one quantity step"
        )

    async def test_a_denied_reduce_only_order_is_an_error(self, caplog):
        denied = FuturesMarketOrderAction(
            exchange=self.exchange,
            symbol=BTC_USDT,
            side=OrderSide.SELL,
            quantity=0.4,
            reduce_only=True,
            denial="Order quantity 0.4 of BTC/USDT:USDT is under one quantity step",
        )

        await self.account.place_orders([denied]).execute()

        (record,) = caplog.records
        assert record.levelno == logging.ERROR

    async def test_an_exit_reaches_the_venue_marked_as_one(self):
        exit_order = _a_market_exit(self.exchange)
        self.exchange.place_orders = AsyncMock(
            spec=FuturesExchangeProtocol.place_orders,
            return_value=[PlacedOrder(order_id="1"), PlacedOrder(order_id="2")],
        )

        await self.account.place_orders([exit_order, self.limit_order]).execute()

        (requests,) = self.exchange.place_orders.await_args.args
        assert [request.is_exit for request in requests] == [True, False]

    async def test_a_reduce_only_order_reaches_the_venue_marked_as_an_exit(self):
        reduce_only_order = FuturesMarketOrderAction(
            exchange=self.exchange,
            symbol=BTC_USDT,
            side=OrderSide.SELL,
            quantity=0.4,
            reduce_only=True,
        )
        self.exchange.place_orders = AsyncMock(
            spec=FuturesExchangeProtocol.place_orders,
            return_value=[PlacedOrder(order_id="1"), PlacedOrder(order_id="2")],
        )

        await self.account.place_orders([reduce_only_order, self.limit_order]).execute()

        (requests,) = self.exchange.place_orders.await_args.args
        assert [request.is_exit for request in requests] == [True, False]

    async def test_a_batch_the_venue_refuses_whole_is_raised_for_the_executor(self):
        self.exchange.place_orders = AsyncMock(
            spec=FuturesExchangeProtocol.place_orders,
            side_effect=ExchangeRecoverableError("40932 batch refused"),
        )

        with pytest.raises(ExchangeRecoverableError, match="40932"):
            await self.batch.execute()

    async def test_an_exit_in_a_batch_the_venue_refuses_whole_is_an_error(self, caplog):
        exit_order = _a_market_exit(self.exchange)
        self.exchange.place_orders = AsyncMock(
            spec=FuturesExchangeProtocol.place_orders,
            side_effect=ExchangeRecoverableError("40932 batch refused"),
        )

        with caplog.at_level(logging.INFO):
            action_result = await self.account.place_orders(
                [exit_order, self.limit_order]
            ).execute()

        assert action_result.orders == ()
        assert [record.levelno for record in caplog.records] == [
            logging.ERROR,
            logging.WARNING,
        ]

    async def test_a_transient_failure_of_a_batch_holding_an_exit_is_never_reported(
        self, caplog
    ):
        exit_order = _a_market_exit(self.exchange)
        self.exchange.place_orders = AsyncMock(
            spec=FuturesExchangeProtocol.place_orders,
            side_effect=ExchangeTransientError("timeout"),
        )

        with caplog.at_level(logging.INFO), pytest.raises(ExchangeTransientError):
            await self.account.place_orders([exit_order, self.limit_order]).execute()

        assert caplog.records == []

    async def test_entries_in_a_batch_refused_whole_for_margin_are_reported_apiece(
        self, caplog
    ):
        self.exchange.place_orders = AsyncMock(
            spec=FuturesExchangeProtocol.place_orders,
            side_effect=InsufficientMarginError("25202 Insufficient balance"),
        )

        with caplog.at_level(logging.INFO):
            action_result = await self.batch.execute()

        assert action_result.orders == ()
        assert [record.levelno for record in caplog.records] == [
            logging.WARNING,
            logging.WARNING,
        ]
        assert len({record.getMessage() for record in caplog.records}) == 2

    async def test_a_batch_whose_every_order_is_denied(self):
        denied = FuturesMarketOrderAction(
            exchange=self.exchange,
            symbol=BTC_USDT,
            side=OrderSide.SELL,
            quantity=0.4,
            denial="under one quantity step",
        )

        action_result = await self.account.place_orders([denied]).execute()

        self.exchange.place_orders.assert_not_awaited()
        assert action_result.orders == ()

    async def test_order_the_venue_rejected(self):
        self.exchange.place_orders = AsyncMock(
            spec=FuturesExchangeProtocol.place_orders,
            return_value=[None, PlacedOrder(order_id="2")],
        )

        batch_result = await self.batch.execute()

        (outcome,) = batch_result.orders
        assert outcome.placed_order.order_id == "2"

    async def test_builders_are_placed_as_the_orders_they_build(self):
        batch = self.account.place_orders(
            [
                self.account.long_entry(BTC_USDT, 1.0).limit(50000.0),
                self.market_order,
            ]
        )

        assert [order.kind for order in batch.orders] == ["limit", "market"]
        assert batch.orders[0].price == 50000.0

    async def test_unsized_builder_in_a_batch(self):
        with pytest.raises(ValueError, match="The order has no size"):
            self.account.place_orders([self.account.long_entry(BTC_USDT)])

    async def test_batch_without_orders(self):
        with pytest.raises(ValueError, match="at least one order"):
            self.account.place_orders([])


class TestBasePlaceOrders:
    class _Venue(FuturesExchangeBase):
        pass

    @pytest.fixture(autouse=True)
    def _setup(
        self,
        limit_order: FuturesLimitOrderAction,
        market_order: FuturesMarketOrderAction,
    ) -> None:
        self.venue = self._Venue()
        self.venue.place_limit_order = AsyncMock(  # type: ignore[method-assign]
            spec=FuturesExchangeBase.place_limit_order,
            return_value=PlacedOrder(order_id="limit"),
        )
        self.venue.place_market_order = AsyncMock(  # type: ignore[method-assign]
            spec=FuturesExchangeBase.place_market_order,
            return_value=PlacedOrder(order_id="market"),
        )
        account = FuturesAccount(self.venue, name="test")
        self.batch = account.place_orders([limit_order, market_order])

    async def test_venue_without_a_batch_endpoint(self):
        batch_result = await self.batch.execute()

        assert [o.placed_order.order_id for o in batch_result.orders] == [
            "limit",
            "market",
        ]
        self.venue.place_limit_order.assert_awaited_once()
        self.venue.place_market_order.assert_awaited_once()

    async def test_limit_order_keeps_its_time_in_force(self):
        await place_in_order(
            self.venue,
            [
                OrderRequest(
                    symbol=BTC_USDT,
                    side=OrderSide.BUY,
                    quantity=1.0,
                    limit_price=50000.0,
                    time_in_force=TimeInForce.POST_ONLY,
                )
            ],
        )

        assert (
            self.venue.place_limit_order.await_args.kwargs["time_in_force"]
            is TimeInForce.POST_ONLY
        )

    async def test_one_order_rejected_by_the_venue(self):
        self.venue.place_limit_order.side_effect = ExchangeRecoverableError("margin")

        batch_result = await self.batch.execute()

        (outcome,) = batch_result.orders
        assert outcome.placed_order.order_id == "market"

    async def test_transient_failure_fails_the_whole_batch(self):
        self.venue.place_limit_order.side_effect = ExchangeTransientError("timeout")

        with pytest.raises(ExchangeTransientError):
            await self.batch.execute()


class TestModifyAction:
    @pytest.fixture(autouse=True)
    async def _setup(
        self,
        limit_order: FuturesLimitOrderAction,
        market_order: FuturesMarketOrderAction,
        make_venue: Callable[..., Mock],
    ) -> None:
        self.exchange = make_venue()
        self.account = FuturesAccount(self.exchange, name="test")
        await self.account._read_instruments([BTC_USDT])
        self.limit_order = limit_order
        self.modify = self.account.modify_orders(
            [
                OrderModification(order_id="a", order=limit_order),
                OrderModification(order_id="b", order=market_order),
            ]
        )

    async def test_modifications_travel_as_one_request(self):
        self.exchange.modify_orders = AsyncMock(
            spec=FuturesExchangeProtocol.modify_orders,
            return_value=[PlacedOrder(order_id="a"), PlacedOrder(order_id="b2")],
        )

        await self.modify.execute()

        (requests,) = self.exchange.modify_orders.await_args.args
        assert [r.order_id for r in requests] == ["a", "b"]
        assert [r.order.limit_price for r in requests] == [50000.0, None]
        assert [r.order.quantity for r in requests] == [1.0, 2.0]

    async def test_each_replacement_keeps_its_own_follow_up(self):
        self.exchange.modify_orders = AsyncMock(
            spec=FuturesExchangeProtocol.modify_orders,
            return_value=[PlacedOrder(order_id="a"), PlacedOrder(order_id="b2")],
        )

        modify_result = await self.modify.execute()

        first, second = modify_result.orders
        assert first.placed_order.order_id == "a"
        assert first.on_filled is self.limit_order.on_filled
        assert second.on_filled is None
        assert first.placement.kind == "limit"
        assert second.placement.kind == "market"

    async def test_a_denied_replacement_cancels_its_resting_order_once_however_often_the_batch_is_retried(
        self,
    ):
        denied = FuturesMarketOrderAction(
            exchange=self.exchange,
            symbol=BTC_USDT,
            side=OrderSide.SELL,
            quantity=0.4,
            denial="under one quantity step",
        )
        modify = self.account.modify_orders(
            [
                OrderModification(order_id="a", order=self.limit_order),
                OrderModification(order_id="b", order=denied),
            ]
        )
        self.exchange.modify_orders = AsyncMock(
            spec=FuturesExchangeProtocol.modify_orders,
            side_effect=[
                ExchangeTransientError("timeout"),
                [PlacedOrder(order_id="a")],
            ],
        )

        await retry_on_transient(modify.execute, max_attempts=2, base_delay=0)

        self.exchange.cancel_order_by_id.assert_awaited_once_with(BTC_USDT, "b")
        (requests,) = self.exchange.modify_orders.await_args.args
        assert [request.order_id for request in requests] == ["a"]

    async def test_denied_replacements_are_cancelled_symbol_by_symbol(self):
        eth_usdt = Symbol.create("ETH/USDT:USDT")
        denied_btc = FuturesMarketOrderAction(
            exchange=self.exchange,
            symbol=BTC_USDT,
            side=OrderSide.SELL,
            quantity=0.4,
            denial="under one quantity step",
        )
        denied_eth = FuturesMarketOrderAction(
            exchange=self.exchange,
            symbol=eth_usdt,
            side=OrderSide.SELL,
            quantity=0.4,
            denial="under one quantity step",
        )
        modify = self.account.modify_orders(
            [
                OrderModification(order_id="b", order=denied_btc),
                OrderModification(order_id="e", order=denied_eth),
            ]
        )

        await modify.execute()

        assert self.exchange.cancel_order_by_id.await_args_list == [
            call(BTC_USDT, "b"),
            call(eth_usdt, "e"),
        ]

    async def test_a_modification_whose_every_replacement_is_denied(self, caplog):
        denied = _a_denied_market_sell(self.exchange)
        modify = self.account.modify_order("b", denied)

        with caplog.at_level(logging.INFO):
            action_result = await modify.execute()

        self.exchange.cancel_order_by_id.assert_awaited_once_with(BTC_USDT, "b")
        self.exchange.modify_orders.assert_not_awaited()
        assert action_result.orders == ()
        (record,) = caplog.records
        assert record.levelno == logging.WARNING
        assert "resting as b" in record.getMessage()

    async def test_a_cancel_the_venue_fails_transiently_is_retried_and_its_report_is_not(
        self, caplog, logged_once
    ):
        denied = _a_denied_market_sell(self.exchange, tag="4h", is_exit=True)
        self.exchange.cancel_order_by_id = AsyncMock(
            spec=FuturesExchangeProtocol.cancel_order_by_id,
            side_effect=[ExchangeTransientError("timeout"), None],
        )
        modify = self.account.modify_order("b", denied)

        with caplog.at_level(logging.INFO):
            await retry_on_transient(modify.execute, max_attempts=2, base_delay=0)

        assert self.exchange.cancel_order_by_id.await_count == 2
        assert logged_once("Exit refused").levelno == logging.ERROR
        assert logged_once("resting as b").levelno == logging.WARNING

    async def test_a_denied_exit_replacement_is_an_error_and_its_resting_order_is_cancelled(
        self, caplog
    ):
        denied = _a_denied_market_sell(self.exchange, tag="4h", is_exit=True)
        modify = self.account.modify_order("b", denied)

        with caplog.at_level(logging.INFO):
            await modify.execute()

        self.exchange.cancel_order_by_id.assert_awaited_once_with(BTC_USDT, "b")
        assert [record.levelno for record in caplog.records] == [
            logging.ERROR,
            logging.WARNING,
        ]
        assert "profile BTC/USDT:USDT@4h" in caplog.records[0].getMessage()
        assert "resting as b" in caplog.records[1].getMessage()

    async def test_a_modification_the_venue_refuses_whole_is_raised_for_the_executor(
        self,
    ):
        self.exchange.modify_orders = AsyncMock(
            spec=FuturesExchangeProtocol.modify_orders,
            side_effect=ExchangeRecoverableError("refused"),
        )

        with pytest.raises(ExchangeRecoverableError, match="refused"):
            await self.modify.execute()

    async def test_an_exit_in_a_modification_the_venue_refuses_whole_is_an_error(
        self, caplog
    ):
        modify = self.account.modify_order("b", _a_market_exit(self.exchange))
        self.exchange.modify_orders = AsyncMock(
            spec=FuturesExchangeProtocol.modify_orders,
            side_effect=ExchangeRecoverableError("refused"),
        )

        with caplog.at_level(logging.INFO):
            modify_result = await modify.execute()

        assert modify_result.orders == ()
        assert [record.levelno for record in caplog.records] == [logging.ERROR]

    async def test_modification_the_venue_rejected(self):
        self.exchange.modify_orders = AsyncMock(
            spec=FuturesExchangeProtocol.modify_orders,
            return_value=[None, PlacedOrder(order_id="b2")],
        )

        modify_result = await self.modify.execute()

        (outcome,) = modify_result.orders
        assert outcome.placed_order.order_id == "b2"

    async def test_batch_without_modifications(self):
        with pytest.raises(ValueError, match="at least one order"):
            self.account.modify_orders([])

    async def test_builder_replacement_reshapes_into_the_order_it_builds(self):
        modify = self.account.modify_orders(
            [
                OrderModification(
                    order_id="a",
                    order=self.account.long_entry(BTC_USDT, 3.0).limit(49000.0),
                )
            ]
        )

        (replacement,) = modify.modifications
        assert replacement.order_id == "a"
        assert replacement.order.quantity == 3.0
        assert replacement.order.price == 49000.0

    async def test_unsized_builder_as_a_replacement(self):
        with pytest.raises(ValueError, match="The order has no size"):
            self.account.modify_order("a", self.account.long_entry(BTC_USDT))

    async def test_one_order_reshaped_alone(self):
        self.exchange.modify_orders.return_value = [PlacedOrder(order_id="a")]
        modify_one = self.account.modify_order("a", self.limit_order)

        modify_result = await modify_one.execute()

        (request,) = self.exchange.modify_orders.await_args.args[0]
        assert request.order_id == "a"
        assert request.order.limit_price == 50000.0
        (outcome,) = modify_result.orders
        assert outcome.on_filled is self.limit_order.on_filled


class TestBaseModifyOrders:
    class _Venue(FuturesExchangeBase):
        pass

    @pytest.fixture(autouse=True)
    def _setup(
        self,
        limit_order: FuturesLimitOrderAction,
        market_order: FuturesMarketOrderAction,
    ) -> None:
        self.venue = self._Venue()
        self.venue.get_open_orders = AsyncMock(  # type: ignore[method-assign]
            spec=FuturesExchangeBase.get_open_orders,
            return_value=[
                Mock(spec=OrderProtocol, order_id="a", reduce_only=None),
                Mock(spec=OrderProtocol, order_id="b", reduce_only=None),
            ],
        )
        self.venue.cancel_order_by_id = AsyncMock(  # type: ignore[method-assign]
            spec=FuturesExchangeBase.cancel_order_by_id
        )
        self.venue.place_limit_order = AsyncMock(  # type: ignore[method-assign]
            spec=FuturesExchangeBase.place_limit_order,
            return_value=PlacedOrder(order_id="limit"),
        )
        self.venue.place_market_order = AsyncMock(  # type: ignore[method-assign]
            spec=FuturesExchangeBase.place_market_order,
            return_value=PlacedOrder(order_id="market"),
        )
        account = FuturesAccount(self.venue, name="test")
        self.modify = account.modify_orders(
            [
                OrderModification(order_id="a", order=limit_order),
                OrderModification(order_id="b", order=market_order),
            ]
        )

    async def test_venue_without_a_modification_endpoint(self):
        modify_result = await self.modify.execute()

        assert [o.placed_order.order_id for o in modify_result.orders] == [
            "limit",
            "market",
        ]
        assert self.venue.cancel_order_by_id.await_count == 2

    async def test_the_lookup_reads_the_open_orders_with_triggers(self):
        await self.modify.execute()

        self.venue.get_open_orders.assert_awaited_once()
        assert self.venue.get_open_orders.await_args.kwargs == {"with_triggers": True}

    async def test_target_no_longer_resting(self):
        self.venue.get_open_orders.return_value = [
            Mock(spec=OrderProtocol, order_id="b", reduce_only=None)
        ]

        modify_result = await self.modify.execute()

        (outcome,) = modify_result.orders
        assert outcome.placed_order.order_id == "market"
        self.venue.place_limit_order.assert_not_awaited()

    async def test_a_reduce_only_target_no_longer_resting_is_an_error(self, caplog):
        reduce_only_order = FuturesLimitOrderAction(
            exchange=Mock(spec=FuturesExchangeProtocol),
            symbol=BTC_USDT,
            side=OrderSide.SELL,
            quantity=1.0,
            price=50000.0,
            reduce_only=True,
        )
        account = FuturesAccount(self.venue, name="test")
        gone = account.modify_orders(
            [OrderModification(order_id="gone", order=reduce_only_order)]
        )

        with caplog.at_level(logging.INFO):
            modify_result = await gone.execute()

        assert modify_result.orders == ()
        (record,) = caplog.records
        assert record.levelno == logging.ERROR
        assert record.getMessage().endswith(
            "skipping its modification; the position may be left without its exit"
        )

    async def test_replacement_rejected_by_the_venue(self):
        self.venue.place_limit_order.side_effect = ExchangeRecoverableError("margin")

        modify_result = await self.modify.execute()

        (outcome,) = modify_result.orders
        assert outcome.placed_order.order_id == "market"

    async def test_transient_failure_fails_the_whole_batch(self):
        self.venue.place_market_order.side_effect = ExchangeTransientError("timeout")

        with pytest.raises(ExchangeTransientError):
            await self.modify.execute()

    async def test_resting_order_whose_flag_cannot_be_read_is_not_cancelled(self):
        class _Unreadable:
            order_id = "a"

            @property
            def reduce_only(self) -> bool:
                raise AttributeError("reduce_only")

        self.venue.get_open_orders.return_value = [_Unreadable()]

        await self.modify.execute()

        self.venue.cancel_order_by_id.assert_not_awaited()


async def _on_filled(placed_order: PlacedOrder, fill: OrderFill | None) -> None:
    pass


def _a_denied_market_sell(
    futures_exchange: Mock, **order_fields: object
) -> FuturesMarketOrderAction:
    return FuturesMarketOrderAction(
        exchange=futures_exchange,
        symbol=BTC_USDT,
        side=OrderSide.SELL,
        quantity=0.4,
        denial="under one quantity step",
        **order_fields,
    )


def _a_market_exit(futures_exchange: Mock) -> FuturesMarketOrderAction:
    return FuturesMarketOrderAction(
        exchange=futures_exchange,
        symbol=BTC_USDT,
        side=OrderSide.SELL,
        quantity=0.4,
        tag="4h",
        is_exit=True,
    )
