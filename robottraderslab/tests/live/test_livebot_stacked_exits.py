import asyncio
from dataclasses import replace
from typing import Any
from unittest.mock import Mock

import pytest
from live_cycle_helpers import BTC, booking, long_position, run

from robottraderslab import Symbol
from robottraderslab.exchanges import OrderSide, PlacedOrder
from robottraderslab.futures import FuturesAccount, FuturesOrderBuilder
from robottraderslab.strategies import BookKeeper, PositionSide, TrackedPosition
from robottraderslab_core.exceptions import InsufficientMarginError

pytestmark = pytest.mark.usefixtures("candle_boundary_clock")

NET_LONG_QUANTITY = 3.0
ENTRY_QUANTITY = 2.0
FIRST_SHARE = 1.0
SECOND_SHARE = 2.0
CLOSED_SHARE = 0.5
RESTING_PRICE = 90.0
YIELDS_BETWEEN_SEND_AND_ANSWER = 5


@pytest.fixture
def held_long(exchange: Mock) -> Mock:
    exchange.get_open_positions.return_value = {
        BTC: long_position(BTC, NET_LONG_QUANTITY)
    }
    return exchange


@pytest.fixture
def hundredth_step(exchange: Mock) -> None:
    exchange.get_instrument.return_value = replace(
        exchange.get_instrument.return_value, quantity_step=0.01
    )


def test_two_stacked_exits_booked_after_an_entry_against_the_net(account, held_long):
    def book(bookkeeper: BookKeeper) -> None:
        bookkeeper.add(account.short_entry(BTC, ENTRY_QUANTITY).tag("b"))
        bookkeeper.add(_tracked_exit(account, FIRST_SHARE, "a"))
        bookkeeper.add(_tracked_exit(account, SECOND_SHARE, "c"))

    run(booking(account, book))

    assert _placed(held_long) == [
        (OrderSide.SELL, FIRST_SHARE, True),
        (OrderSide.SELL, SECOND_SHARE, True),
        (OrderSide.SELL, ENTRY_QUANTITY, False),
    ]


def test_an_entry_the_venue_refuses_for_margin_after_exits_sent_ahead_of_it(
    account, held_long
):
    def refuse_the_entry(*, reduce_only: bool, **_order: Any) -> PlacedOrder:
        if not reduce_only:
            raise InsufficientMarginError("no free margin")
        return PlacedOrder(order_id="market-1")

    held_long.place_market_order.side_effect = refuse_the_entry

    def book(bookkeeper: BookKeeper) -> None:
        bookkeeper.add(account.short_entry(BTC, ENTRY_QUANTITY).tag("b"))
        bookkeeper.add(_tracked_exit(account, FIRST_SHARE, "a"))
        bookkeeper.add(_tracked_exit(account, SECOND_SHARE, "c"))

    run(booking(account, book))

    assert _placed(held_long) == [
        (OrderSide.SELL, FIRST_SHARE, True),
        (OrderSide.SELL, SECOND_SHARE, True),
        (OrderSide.SELL, ENTRY_QUANTITY, False),
    ]


def test_an_exit_booked_after_an_action_that_stands_ahead_of_the_entry(
    account, held_long
):
    events = _watch_venue_sends(held_long)

    def book(bookkeeper: BookKeeper) -> None:
        symbol_cancel = bookkeeper.add(account.cancel_orders(BTC), after=())
        bookkeeper.add(account.short_entry(BTC, ENTRY_QUANTITY).tag("b"))
        bookkeeper.add(_tracked_exit(account, FIRST_SHARE, "a"), after=symbol_cancel)

    run(booking(account, book))

    assert events == [
        "cancel sent",
        "cancel answered",
        "exit sent",
        "exit answered",
        "entry sent",
        "entry answered",
    ]


def test_an_exit_booked_after_a_cancel_booked_after_the_entry(account, held_long):
    events = _watch_venue_sends(held_long)

    def book(bookkeeper: BookKeeper) -> None:
        bookkeeper.add(account.short_entry(BTC, ENTRY_QUANTITY).tag("b"))
        symbol_cancel = bookkeeper.add(account.cancel_orders(BTC), after=())
        bookkeeper.add(_tracked_exit(account, FIRST_SHARE, "a"), after=symbol_cancel)

    run(booking(account, book))

    assert events == [
        "cancel sent",
        "cancel answered",
        "exit sent",
        "exit answered",
        "entry sent",
        "entry answered",
    ]


def test_an_entry_booked_to_wait_on_nothing_runs_after_the_exit(account, held_long):
    events = _watch_venue_sends(held_long)

    def book(bookkeeper: BookKeeper) -> None:
        bookkeeper.add(account.short_entry(BTC, ENTRY_QUANTITY).tag("b"), after=())
        bookkeeper.add(_tracked_exit(account, FIRST_SHARE, "a"))

    run(booking(account, book))

    assert events == [
        "exit sent",
        "exit answered",
        "entry sent",
        "entry answered",
    ]


def test_an_entry_booked_after_a_cancel_runs_after_the_cancel_and_the_exits(
    account, held_long
):
    events = _watch_venue_sends(held_long)

    def book(bookkeeper: BookKeeper) -> None:
        symbol_cancel = bookkeeper.add(account.cancel_orders(BTC), after=())
        bookkeeper.add(
            account.short_entry(BTC, ENTRY_QUANTITY).tag("b"), after=symbol_cancel
        )
        bookkeeper.add(_tracked_exit(account, FIRST_SHARE, "a"))
        bookkeeper.add(_tracked_exit(account, SECOND_SHARE, "c"))

    run(booking(account, book))

    assert _placed(held_long) == [
        (OrderSide.SELL, FIRST_SHARE, True),
        (OrderSide.SELL, SECOND_SHARE, True),
        (OrderSide.SELL, ENTRY_QUANTITY, False),
    ]
    assert events == [
        "cancel sent",
        "cancel answered",
        "exit sent",
        "exit answered",
        "exit sent",
        "exit answered",
        "entry sent",
        "entry answered",
    ]


def test_two_stacked_exits_in_a_batch_booked_after_an_entry_against_the_net(
    account, held_long
):
    held_long.place_orders.return_value = [
        PlacedOrder(order_id="batched-1"),
        PlacedOrder(order_id="batched-2"),
    ]

    def book(bookkeeper: BookKeeper) -> None:
        bookkeeper.add(account.short_entry(BTC, ENTRY_QUANTITY).tag("b"))
        bookkeeper.add(
            account.place_orders(
                [
                    _tracked_exit(account, FIRST_SHARE, "a"),
                    _tracked_exit(account, SECOND_SHARE, "c"),
                ]
            )
        )

    run(booking(account, book))

    assert _venue_calls(held_long) == [
        ("batch", (OrderSide.SELL, FIRST_SHARE, True)),
        ("batch", (OrderSide.SELL, SECOND_SHARE, True)),
        ("market", (OrderSide.SELL, ENTRY_QUANTITY, False)),
    ]


def test_an_exit_booked_behind_a_cancel_of_the_symbol(account, held_long):
    def book(bookkeeper: BookKeeper) -> None:
        bookkeeper.add(account.short_entry(BTC, ENTRY_QUANTITY).tag("b"))
        bookkeeper.add(account.cancel_orders(BTC))
        bookkeeper.add(_tracked_exit(account, FIRST_SHARE, "a"))

    run(booking(account, book))

    assert _venue_calls(held_long) == [
        ("cancel", (BTC,)),
        ("market", (OrderSide.SELL, FIRST_SHARE, True)),
        ("market", (OrderSide.SELL, ENTRY_QUANTITY, False)),
    ]


def test_an_exit_booked_behind_a_close_of_a_share(account, held_long):
    def book(bookkeeper: BookKeeper) -> None:
        bookkeeper.add(account.short_entry(BTC, ENTRY_QUANTITY).tag("b"))
        bookkeeper.add(account.close_position(BTC, CLOSED_SHARE).tag("c"))
        bookkeeper.add(_tracked_exit(account, FIRST_SHARE, "a"))

    run(booking(account, book))

    assert _venue_calls(held_long) == [
        ("market", (OrderSide.SELL, NET_LONG_QUANTITY * CLOSED_SHARE, True)),
        ("market", (OrderSide.SELL, FIRST_SHARE, True)),
        ("market", (OrderSide.SELL, ENTRY_QUANTITY, False)),
    ]


def test_an_exit_behind_a_close_that_stays_is_counted_against_what_the_close_leaves(
    account, held_long
):
    _answer_the_entry(held_long, refuses=True)

    def book(bookkeeper: BookKeeper) -> None:
        bookkeeper.add(account.short_entry(BTC, ENTRY_QUANTITY).tag("b"))
        resting = bookkeeper.add(
            account.long_entry(BTC, FIRST_SHARE).limit(price=RESTING_PRICE).tag("c")
        )
        bookkeeper.add(
            account.close_position(BTC, CLOSED_SHARE).tag("c"), after=resting
        )
        bookkeeper.add(_tracked_exit(account, FIRST_SHARE, "a"))

    run(booking(account, book))

    assert _placed(held_long) == [
        (OrderSide.SELL, ENTRY_QUANTITY, False),
        (OrderSide.SELL, NET_LONG_QUANTITY * CLOSED_SHARE, True),
        (OrderSide.SELL, FIRST_SHARE, True),
    ]


@pytest.mark.parametrize(
    ("held", "closing_ratio", "sent"), [(0.1, 0.7, 0.07), (0.03, 2 / 3, 0.02)]
)
def test_a_close_of_a_share_sends_the_exact_share_the_step_allows(
    account, exchange, hundredth_step, held, closing_ratio, sent
):
    exchange.get_open_positions.return_value = {BTC: long_position(BTC, held)}

    def book(bookkeeper: BookKeeper) -> None:
        bookkeeper.add(account.close_position(BTC, closing_ratio).tag("c"))

    run(booking(account, book))

    assert _placed(exchange) == [(OrderSide.SELL, sent, True)]


def test_an_exit_booked_behind_a_close_of_a_share_sends_what_the_close_left(
    account, exchange, hundredth_step
):
    exchange.get_open_positions.return_value = {BTC: long_position(BTC, 0.03)}

    def book(bookkeeper: BookKeeper) -> None:
        bookkeeper.add(account.close_position(BTC, 2 / 3).tag("c"))
        bookkeeper.add(_tracked_exit(account, 0.01, "a"))

    run(booking(account, book))

    assert _placed(exchange) == [
        (OrderSide.SELL, 0.02, True),
        (OrderSide.SELL, 0.01, True),
    ]


def test_a_tracked_position_closed_by_a_decimal_ratio_sends_its_exact_share(
    account, exchange, hundredth_step
):
    exchange.get_open_positions.return_value = {BTC: long_position(BTC, 0.1)}

    def book(bookkeeper: BookKeeper) -> None:
        bookkeeper.add(
            account.close_tracked_position(
                BTC, TrackedPosition(PositionSide.LONG, 0.1), closing_ratio=0.7
            ).tag("a")
        )

    run(booking(account, book))

    assert _placed(exchange) == [(OrderSide.SELL, 0.07, True)]


def _tracked_exit(
    account: FuturesAccount, share: float, tag: str
) -> FuturesOrderBuilder:
    return account.close_tracked_position(
        BTC, TrackedPosition(PositionSide.LONG, share)
    ).tag(tag)


def _placed(futures_exchange: Mock) -> list[tuple[OrderSide, float, bool]]:
    return [
        (
            placed.kwargs["side"],
            placed.kwargs["quantity"],
            placed.kwargs["reduce_only"],
        )
        for placed in futures_exchange.place_market_order.await_args_list
    ]


def _watch_venue_sends(futures_exchange: Mock) -> list[str]:
    events: list[str] = []

    async def place(*, reduce_only: bool, **_order: Any) -> PlacedOrder:
        name = "exit" if reduce_only else "entry"
        events.append(f"{name} sent")
        for _ in range(YIELDS_BETWEEN_SEND_AND_ANSWER):
            await asyncio.sleep(0)
        events.append(f"{name} answered")
        return PlacedOrder(order_id="market-1")

    async def symbol_cancel(_symbol: Symbol) -> None:
        events.append("cancel sent")
        for _ in range(YIELDS_BETWEEN_SEND_AND_ANSWER):
            await asyncio.sleep(0)
        events.append("cancel answered")

    futures_exchange.place_market_order.side_effect = place
    futures_exchange.cancel_orders_for_symbol.side_effect = symbol_cancel
    return events


def _venue_calls(futures_exchange: Mock) -> list[tuple[str, tuple[Any, ...]]]:
    calls: list[tuple[str, tuple[Any, ...]]] = []
    for name, args, kwargs in futures_exchange.mock_calls:
        if name == "place_market_order":
            calls.append(
                (
                    "market",
                    (kwargs["side"], kwargs["quantity"], kwargs["reduce_only"]),
                )
            )
        elif name == "place_orders":
            calls.extend(
                (
                    "batch",
                    (
                        order_request.side,
                        order_request.quantity,
                        order_request.reduce_only,
                    ),
                )
                for order_request in args[0]
            )
        elif name == "cancel_orders_for_symbol":
            calls.append(("cancel", args))
    return calls


def _answer_the_entry(futures_exchange: Mock, *, refuses: bool) -> None:
    answered: list[bool] = []

    def place(*, reduce_only: bool, **_order: Any) -> PlacedOrder:
        first_order = not answered
        answered.append(True)
        if refuses and first_order:
            raise InsufficientMarginError("no free margin")
        return PlacedOrder(order_id="market-1")

    futures_exchange.place_market_order.side_effect = place
