import asyncio

import pytest

from robottraderslab_core import Symbol
from robottraderslab_core.exceptions import ExchangeTransientError
from robottraderslab_core.exchanges import OrderSide, PlacedOrder, VenueFill


async def test_placed_order_fetches_details_via_callback():
    async def mock_get_fill():
        return VenueFill(
            order_id="test_123",
            symbol=Symbol.create("BTC/USDT:USDT"),
            side=OrderSide.BUY,
            quantity=1.5,
        )

    placed_order = PlacedOrder(order_id="test_123", get_fill=mock_get_fill)

    order_fill = await placed_order.get_fill()

    assert order_fill.order_id == "test_123"
    assert order_fill.quantity == 1.5


async def test_placed_order_has_default_callback():
    placed_order = PlacedOrder(order_id="test_123")

    order_fill = await placed_order.get_fill()

    assert order_fill is None


async def test_a_fill_that_was_read_is_not_asked_of_the_venue_again():
    reads = []

    async def get_fill():
        reads.append("read")
        return _a_fill()

    placed_order = PlacedOrder(order_id="test_123", get_fill=get_fill)

    first_read = await placed_order.read_fill()
    second_read = await placed_order.read_fill()

    assert first_read == second_read == _a_fill()
    assert reads == ["read"]


async def test_a_read_that_found_no_fill_is_made_again_by_the_next_caller():
    answers = [None, _a_fill()]
    reads = []

    async def get_fill():
        reads.append("read")
        return answers.pop(0)

    placed_order = PlacedOrder(order_id="test_123", get_fill=get_fill)

    first_read = await placed_order.read_fill()
    second_read = await placed_order.read_fill()

    assert first_read is None
    assert second_read == _a_fill()
    assert reads == ["read", "read"]


async def test_callers_asking_while_the_read_is_out_share_it():
    reads = []
    release = asyncio.Event()

    async def get_fill():
        reads.append("read")
        await release.wait()
        return _a_fill()

    placed_order = PlacedOrder(order_id="test_123", get_fill=get_fill)

    readers = asyncio.gather(*(placed_order.read_fill() for _ in range(3)))
    await asyncio.sleep(0)
    release.set()
    fills = await readers

    assert fills == [_a_fill()] * 3
    assert reads == ["read"]


async def test_a_read_that_failed_is_made_again_by_the_next_caller():
    errors = [ExchangeTransientError("timeout")]

    async def get_fill():
        if errors:
            raise errors.pop(0)
        return _a_fill()

    placed_order = PlacedOrder(order_id="test_123", get_fill=get_fill)

    with pytest.raises(ExchangeTransientError):
        await placed_order.read_fill()
    second_read = await placed_order.read_fill()

    assert second_read == _a_fill()


async def test_a_caller_waiting_on_a_read_that_failed_gets_its_error():
    release = asyncio.Event()

    async def get_fill():
        await release.wait()
        raise ExchangeTransientError("timeout")

    placed_order = PlacedOrder(order_id="test_123", get_fill=get_fill)

    readers = asyncio.gather(
        placed_order.read_fill(), placed_order.read_fill(), return_exceptions=True
    )
    await asyncio.sleep(0)
    release.set()
    first_outcome, second_outcome = await readers

    assert isinstance(first_outcome, ExchangeTransientError)
    assert isinstance(second_outcome, ExchangeTransientError)


def _a_fill() -> VenueFill:
    return VenueFill(
        order_id="test_123",
        symbol=Symbol.create("BTC/USDT:USDT"),
        side=OrderSide.BUY,
        quantity=1.5,
    )
