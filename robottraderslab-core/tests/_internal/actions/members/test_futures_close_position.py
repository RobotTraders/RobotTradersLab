import logging
from collections.abc import Callable
from datetime import datetime
from functools import partial
from unittest.mock import Mock

import pytest

from robottraderslab_core import Symbol
from robottraderslab_core.exceptions import (
    ExchangeRecoverableError,
    ExchangeTransientError,
)
from robottraderslab_core.exchanges import (
    FuturesExchangeProtocol,
    Instrument,
    OrderSide,
    PlacedOrder,
    PositionSide,
    PositionSnapshot,
    TimeInForce,
)
from robottraderslab_core.futures import read_account_state
from robottraderslab_core.futures.futures_close_position import (
    ClosePositionAction,
    validate_closing_ratio,
)

BTC_USDT = Symbol.create("BTC/USDT:USDT")


def _held(side: PositionSide, quantity: float) -> dict[Symbol, PositionSnapshot]:
    return {
        BTC_USDT: PositionSnapshot(
            symbol=BTC_USDT,
            side=side,
            quantity=quantity,
            average_entry_price=100.0,
            entry_time=datetime(2026, 5, 1),
            leverage=1.0,
            liquidation_price=1.0,
            stop_loss_price=None,
            take_profit_price=None,
        )
    }


def _holding(venue: Mock) -> Mock:
    venue.get_open_positions.return_value = _held(PositionSide.LONG, 2.0)
    venue.place_market_order.return_value = PlacedOrder(order_id="close-1")
    venue.place_limit_order.return_value = PlacedOrder(order_id="close-1")
    return venue


@pytest.fixture
def make_venue() -> Callable[..., Mock]:
    def make(
        quantity_step: float = 1e-8, minimum_order_value: float | None = None
    ) -> Mock:
        venue = Mock(spec=FuturesExchangeProtocol)
        venue.get_account_state.side_effect = partial(read_account_state, venue)
        venue.get_instrument.return_value = Instrument(
            quantity_step=quantity_step,
            minimum_order_value=minimum_order_value,
            maximum_leverage=None,
            maximum_order_quantity=None,
            maximum_market_order_quantity=None,
        )
        return venue

    return make


@pytest.fixture
def venue(make_venue: Callable[..., Mock]) -> Mock:
    return _holding(make_venue(quantity_step=0.001))


async def test_an_order_whose_answer_never_came_is_remembered(venue):
    venue.place_market_order.side_effect = ExchangeTransientError("timed out")
    close = ClosePositionAction(exchange=venue, symbol=BTC_USDT)

    with pytest.raises(ExchangeTransientError):
        await close.execute()

    assert close.unanswered_order == (OrderSide.SELL, 2.0)


async def test_a_position_read_that_timed_out_sent_no_order(venue):
    venue.get_open_positions.side_effect = ExchangeTransientError("timed out")
    close = ClosePositionAction(exchange=venue, symbol=BTC_USDT)

    with pytest.raises(ExchangeTransientError):
        await close.execute()

    assert close.unanswered_order is None


async def test_an_order_the_venue_refused_was_answered(venue):
    venue.place_market_order.side_effect = ExchangeRecoverableError("refused")
    close = ClosePositionAction(exchange=venue, symbol=BTC_USDT)

    with pytest.raises(ExchangeRecoverableError):
        await close.execute()

    assert close.unanswered_order is None


async def test_closes_at_market_what_the_venue_holds_when_it_runs(venue):
    close = ClosePositionAction(exchange=venue, symbol=BTC_USDT, reason="exit")

    await close.execute()

    venue.get_open_positions.assert_awaited_once_with([BTC_USDT])
    venue.place_market_order.assert_awaited_once_with(
        symbol=BTC_USDT,
        side=OrderSide.SELL,
        quantity=2.0,
        reduce_only=True,
        client_order_id=close.client_order_id,
        reason="exit",
        extra_fields=None,
        params={},
    )


async def test_a_closing_ratio_closes_that_share_of_the_held_position(venue):
    close = ClosePositionAction(exchange=venue, symbol=BTC_USDT, closing_ratio=0.5)

    await close.execute()

    assert venue.place_market_order.await_args.kwargs["quantity"] == 1.0


async def test_a_share_is_cut_to_the_step(venue):
    close = ClosePositionAction(exchange=venue, symbol=BTC_USDT, closing_ratio=0.1667)

    await close.execute()

    assert venue.place_market_order.await_args.kwargs["quantity"] == 0.333


async def test_a_share_under_one_step(venue):
    close = ClosePositionAction(exchange=venue, symbol=BTC_USDT, closing_ratio=0.0001)

    with pytest.raises(ExchangeRecoverableError, match="under one quantity step"):
        await close.execute()

    venue.place_market_order.assert_not_awaited()


async def test_a_share_leaving_a_remainder_under_the_minimum(make_venue):
    venue = _holding(make_venue(quantity_step=0.001, minimum_order_value=150.0))
    close = ClosePositionAction(exchange=venue, symbol=BTC_USDT, closing_ratio=0.5)

    await close.execute()

    assert venue.place_market_order.await_args.kwargs["quantity"] == 2.0


async def test_a_share_leaving_a_remainder_at_the_minimum(make_venue):
    venue = _holding(make_venue(quantity_step=0.001, minimum_order_value=100.0))
    close = ClosePositionAction(exchange=venue, symbol=BTC_USDT, closing_ratio=0.5)

    await close.execute()

    assert venue.place_market_order.await_args.kwargs["quantity"] == 1.0


async def test_a_limit_share_values_its_remainder_at_the_limit_price(make_venue):
    venue = _holding(make_venue(quantity_step=0.001, minimum_order_value=150.0))
    close = ClosePositionAction(
        exchange=venue, symbol=BTC_USDT, closing_ratio=0.5, limit_price=200.0
    )

    await close.execute()

    assert venue.place_limit_order.await_args.kwargs["quantity"] == 1.0


async def test_a_short_is_closed_with_a_buy(venue):
    venue.get_open_positions.return_value = _held(PositionSide.SHORT, 2.0)
    close = ClosePositionAction(exchange=venue, symbol=BTC_USDT)

    await close.execute()

    assert venue.place_market_order.await_args.kwargs["side"] == OrderSide.BUY


async def test_a_limit_close_rests_reduce_only_at_its_price(venue):
    close = ClosePositionAction(
        exchange=venue,
        symbol=BTC_USDT,
        limit_price=120.0,
        time_in_force=TimeInForce.POST_ONLY,
    )

    await close.execute()

    venue.place_limit_order.assert_awaited_once_with(
        symbol=BTC_USDT,
        side=OrderSide.SELL,
        quantity=2.0,
        price=120.0,
        reduce_only=True,
        client_order_id=close.client_order_id,
        time_in_force=TimeInForce.POST_ONLY,
        reason=None,
        extra_fields=None,
        params={},
    )
    venue.place_market_order.assert_not_awaited()


async def test_the_placement_reports_the_quantity_resolved_when_it_ran(venue):
    close = ClosePositionAction(
        exchange=venue, symbol=BTC_USDT, closing_ratio=0.5, limit_price=120.0
    )

    closed = await close.execute()

    placement = closed.orders[0].placement
    assert placement.quantity == 1.0
    assert placement.side == OrderSide.SELL
    assert placement.kind == "limit"
    assert placement.price == 120.0


async def test_a_flat_symbol_closes_nothing(venue, caplog):
    venue.get_open_positions.return_value = {}
    close = ClosePositionAction(exchange=venue, symbol=BTC_USDT)

    with caplog.at_level(logging.INFO):
        closed = await close.execute()

    assert closed.orders == ()
    venue.place_market_order.assert_not_awaited()
    assert [record.levelno for record in caplog.records] == [logging.INFO]
    assert "No position on `BTC/USDT:USDT` to close" in caplog.text


async def test_the_fill_callback_follows_the_placed_close(venue):
    async def on_filled(placed_order, fill):
        pass

    close = ClosePositionAction(exchange=venue, symbol=BTC_USDT, on_filled=on_filled)

    closed = await close.execute()

    assert closed.orders[0].on_filled is on_filled


@pytest.mark.parametrize("closing_ratio", [0.0, -0.5, 1.5, float("nan")])
def test_a_closing_ratio_outside_a_share(closing_ratio):
    with pytest.raises(ValueError, match="`closing_ratio` must be within"):
        validate_closing_ratio(closing_ratio)


@pytest.mark.parametrize("closing_ratio", [1e-9, 0.5, 1.0])
def test_a_closing_ratio_within_a_share(closing_ratio):
    validate_closing_ratio(closing_ratio)
