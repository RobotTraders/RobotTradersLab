import asyncio

import pytest
from venue_double_helpers import (
    ABOVE_POSITION_REFUSAL,
    BOOKING_FIELD,
    BOOKING_VENUE,
    BTC,
    BUY,
    ETH,
    FIRST_OPEN,
    MARGIN_REFUSAL,
    NO_ORDER_ANSWER,
    NO_POSITION_REFUSAL,
    POSITION_READ_REFUSAL,
    SELL,
    UNREPORTED,
    Answer,
    Arrival,
    CandleFill,
    FillsPart,
    Judging,
    OrderKind,
    OutsideClose,
    Refusal,
    RefusalReason,
    ReleasedOrder,
    StrictVenue,
    VenueOptions,
    new_strict_venue,
    play_candle,
)
from venue_scenario_helpers import STEPS_PER_UNIT, UNIT, A, B

from robottraderslab.exceptions import (
    ExchangeRecoverableError,
    ExchangeTransientError,
    InsufficientMarginError,
)
from robottraderslab.exchanges import (
    OrderRequest,
    OrderSide,
    StopLoss,
    TakeProfit,
    next_client_order_id,
)
from robottraderslab.strategies import tag_of
from robottraderslab_core.engine import StepCount, position_steps

RESTING_PRICE = 90.0
TAKE_PROFIT_PRICE = 110.0
FIRST_BOOKING = {BOOKING_VENUE: {BOOKING_FIELD: "first booking"}}
SECOND_BOOKING = {BOOKING_VENUE: {BOOKING_FIELD: "second booking"}}
LOCKED = VenueOptions(locks_position=True)
MINIMUM_ORDER_VALUE = 200.0


@pytest.fixture
def venue() -> StrictVenue:
    """A strict venue that has played one candle, so a market order fills at once."""
    strict_venue = new_strict_venue()
    play_candle(strict_venue, 0)
    return strict_venue


@pytest.fixture
async def long_venue(venue: StrictVenue) -> StrictVenue:
    """The venue holding a long of 2 units, recording afresh from there."""
    await _hold(venue, 2)
    venue.watch(VenueOptions())
    return venue


async def test_each_order_is_recorded_as_it_arrives_with_the_position_it_meets(
    long_venue,
):
    await long_venue.place_orders(
        [
            OrderRequest(
                symbol=BTC,
                side=SELL,
                quantity=UNIT,
                reduce_only=True,
                client_order_id=next_client_order_id(A),
            ),
            OrderRequest(
                symbol=BTC,
                side=BUY,
                quantity=UNIT,
                limit_price=RESTING_PRICE,
                client_order_id=next_client_order_id(B),
            ),
        ]
    )
    await long_venue.place_market_order(
        BTC,
        SELL,
        UNIT,
        reduce_only=True,
        trigger_price=RESTING_PRICE,
        client_order_id=next_client_order_id(A),
    )

    assert long_venue.arrivals == [
        Arrival(
            symbol=BTC,
            side=SELL,
            steps=STEPS_PER_UNIT,
            reduce_only=True,
            kind=OrderKind.MARKET,
            tag=A,
            call=1,
            held_steps=2 * STEPS_PER_UNIT,
            judged_as=1,
            judged_held_steps=2 * STEPS_PER_UNIT,
        ),
        Arrival(
            symbol=BTC,
            side=BUY,
            steps=STEPS_PER_UNIT,
            reduce_only=False,
            kind=OrderKind.LIMIT,
            tag=B,
            call=1,
            held_steps=STEPS_PER_UNIT,
            judged_as=2,
            judged_held_steps=STEPS_PER_UNIT,
            price=RESTING_PRICE,
        ),
        Arrival(
            symbol=BTC,
            side=SELL,
            steps=STEPS_PER_UNIT,
            reduce_only=True,
            kind=OrderKind.TRIGGER,
            tag=A,
            call=2,
            held_steps=STEPS_PER_UNIT,
            judged_as=3,
            judged_held_steps=STEPS_PER_UNIT,
            price=RESTING_PRICE,
        ),
    ]


async def test_a_second_order_arrives_before_the_first_is_answered(venue):
    await asyncio.gather(
        venue.place_market_order(
            BTC, BUY, UNIT, client_order_id=next_client_order_id(A)
        ),
        venue.place_market_order(
            BTC, BUY, UNIT, client_order_id=next_client_order_id(B)
        ),
    )

    assert [arrival.held_steps for arrival in venue.arrivals] == [0, 0]
    assert await _held_steps(venue) == 2 * STEPS_PER_UNIT


async def test_two_orders_in_flight_judged_in_reverse(venue):
    venue.watch(VenueOptions(judging=Judging.IN_REVERSE))

    await asyncio.gather(
        venue.place_market_order(
            BTC, BUY, UNIT, client_order_id=next_client_order_id(A)
        ),
        venue.place_market_order(
            BTC, BUY, 2 * UNIT, client_order_id=next_client_order_id(B)
        ),
    )

    assert [
        (arrival.tag, arrival.judged_as, arrival.judged_held_steps)
        for arrival in venue.arrivals
    ] == [(A, 2, 2 * STEPS_PER_UNIT), (B, 1, 0)]


@pytest.mark.parametrize(
    ("held_units", "side", "units", "answer"),
    [
        pytest.param(
            2, SELL, 3, ABOVE_POSITION_REFUSAL, id="larger than the long it closes"
        ),
        pytest.param(0, SELL, 1, NO_POSITION_REFUSAL, id="on a flat symbol"),
        pytest.param(2, BUY, 1, NO_POSITION_REFUSAL, id="on the side of the long"),
    ],
)
async def test_a_reduce_only_order_the_position_cannot_take(
    venue, held_units, side, units, answer
):
    await _hold(venue, held_units)
    venue.watch(VenueOptions())

    with pytest.raises(ExchangeRecoverableError, match=answer):
        await venue.place_market_order(
            BTC,
            side,
            units * UNIT,
            reduce_only=True,
            client_order_id=next_client_order_id(A),
        )

    assert venue.refusals == [
        Refusal(venue.arrivals[0], RefusalReason.POSITION, answer)
    ]
    assert await _held_steps(venue) == held_units * STEPS_PER_UNIT


async def test_a_batch_member_the_position_cannot_take(long_venue, caplog):
    placed = await long_venue.place_orders(
        [
            OrderRequest(
                symbol=BTC,
                side=SELL,
                quantity=3 * UNIT,
                reduce_only=True,
                client_order_id=next_client_order_id(A),
                is_exit=True,
            ),
            OrderRequest(
                symbol=BTC,
                side=BUY,
                quantity=UNIT,
                limit_price=RESTING_PRICE,
                client_order_id=next_client_order_id(B),
            ),
        ]
    )

    assert placed[0] is None
    assert placed[1] is not None
    assert long_venue.refusals == [
        Refusal(long_venue.arrivals[0], RefusalReason.POSITION, ABOVE_POSITION_REFUSAL)
    ]
    assert [
        record.levelname
        for record in caplog.records
        if ABOVE_POSITION_REFUSAL in record.getMessage()
    ] == ["ERROR"]


@pytest.mark.parametrize(
    ("trigger_price", "kind"),
    [
        pytest.param(None, OrderKind.LIMIT, id="resting at its price"),
        pytest.param(RESTING_PRICE, OrderKind.TRIGGER, id="behind a trigger"),
    ],
)
async def test_a_limit_order_placed_on_its_own(venue, trigger_price, kind):
    await venue.place_limit_order(
        BTC,
        BUY,
        UNIT,
        RESTING_PRICE,
        trigger_price=trigger_price,
        client_order_id=next_client_order_id(A),
    )

    assert [arrival.kind for arrival in venue.arrivals] == [kind]


async def test_a_reduce_only_order_of_the_whole_position(long_venue):
    await long_venue.place_market_order(
        BTC,
        SELL,
        2 * UNIT,
        reduce_only=True,
        client_order_id=next_client_order_id(A),
    )

    assert long_venue.refusals == []
    assert await _held_steps(long_venue) == 0


async def test_a_market_order_scripted_to_be_refused_for_margin(venue):
    venue.watch(VenueOptions(answers={A: Answer.REFUSED}))

    with pytest.raises(InsufficientMarginError):
        await venue.place_market_order(
            BTC, BUY, UNIT, client_order_id=next_client_order_id(A)
        )

    assert venue.refusals == [
        Refusal(venue.arrivals[0], RefusalReason.MARGIN, MARGIN_REFUSAL)
    ]
    assert await _held_steps(venue) == 0


async def test_a_market_order_scripted_to_give_up_fills_all_the_same(venue):
    venue.watch(VenueOptions(answers={A: Answer.GIVES_UP}))

    with pytest.raises(ExchangeTransientError):
        await venue.place_market_order(
            BTC, BUY, UNIT, client_order_id=next_client_order_id(A)
        )

    assert await _held_steps(venue) == STEPS_PER_UNIT


async def test_a_market_order_scripted_to_read_no_fill_fills_all_the_same(venue):
    venue.watch(VenueOptions(answers={A: Answer.READS_NO_FILL}))

    placed = await venue.place_market_order(
        BTC, BUY, UNIT, client_order_id=next_client_order_id(A)
    )

    assert await placed.get_fill() is None
    assert await _held_steps(venue) == STEPS_PER_UNIT


async def test_a_market_order_of_a_tag_the_script_names_nowhere_fills(venue):
    venue.watch(VenueOptions(answers={A: Answer.REFUSED}))

    placed = await venue.place_market_order(
        BTC, BUY, UNIT, client_order_id=next_client_order_id(B)
    )

    filled = await placed.get_fill()
    assert filled.quantity == UNIT
    assert venue.refusals == []


@pytest.mark.parametrize(
    "side",
    [
        pytest.param(BUY, id="growing the long"),
        pytest.param(SELL, id="against the long"),
    ],
)
async def test_without_free_margin_an_order_that_is_not_reduce_only(long_venue, side):
    long_venue.watch(VenueOptions(no_free_margin=True))

    with pytest.raises(InsufficientMarginError):
        await long_venue.place_limit_order(
            BTC,
            side,
            UNIT,
            RESTING_PRICE,
            client_order_id=next_client_order_id(A),
        )

    assert long_venue.refusals == [
        Refusal(long_venue.arrivals[0], RefusalReason.MARGIN, MARGIN_REFUSAL)
    ]


async def test_without_free_margin_a_reduce_only_order_within_the_position(
    long_venue,
):
    long_venue.watch(VenueOptions(no_free_margin=True))

    await long_venue.place_market_order(
        BTC,
        SELL,
        UNIT,
        reduce_only=True,
        client_order_id=next_client_order_id(A),
    )

    assert long_venue.refusals == []
    assert await _held_steps(long_venue) == STEPS_PER_UNIT


async def test_a_market_order_scripted_to_fill_in_part(venue):
    venue.watch(VenueOptions(answers={A: FillsPart(UNIT)}))

    placed = await venue.place_market_order(
        BTC, BUY, 2 * UNIT, client_order_id=next_client_order_id(A)
    )

    filled = await placed.get_fill()
    assert filled.quantity == UNIT
    assert [arrival.steps for arrival in venue.arrivals] == [2 * STEPS_PER_UNIT]
    assert await _held_steps(venue) == STEPS_PER_UNIT


async def test_a_cancel_recorded_with_the_order_it_cancels(long_venue):
    resting = await long_venue.place_limit_order(
        BTC, BUY, UNIT, RESTING_PRICE, client_order_id=next_client_order_id(B)
    )
    long_venue.watch(VenueOptions())

    await asyncio.gather(
        long_venue.cancel_order_by_id(BTC, resting.order_id),
        long_venue.place_market_order(
            BTC, SELL, UNIT, reduce_only=True, client_order_id=next_client_order_id(A)
        ),
    )

    assert long_venue.arrivals == [
        Arrival(
            symbol=BTC,
            side=BUY,
            steps=STEPS_PER_UNIT,
            reduce_only=False,
            kind=OrderKind.CANCEL,
            tag=B,
            call=1,
            held_steps=2 * STEPS_PER_UNIT,
            judged_as=1,
            judged_held_steps=2 * STEPS_PER_UNIT,
        ),
        Arrival(
            symbol=BTC,
            side=SELL,
            steps=STEPS_PER_UNIT,
            reduce_only=True,
            kind=OrderKind.MARKET,
            tag=A,
            call=2,
            held_steps=2 * STEPS_PER_UNIT,
            judged_as=2,
            judged_held_steps=2 * STEPS_PER_UNIT,
        ),
    ]
    assert await long_venue.get_open_orders([BTC]) == []


async def test_a_cancel_of_every_order_of_the_symbol(long_venue):
    await long_venue.place_limit_order(
        BTC, BUY, UNIT, RESTING_PRICE, client_order_id=next_client_order_id(A)
    )
    await long_venue.place_limit_order(
        BTC, BUY, 2 * UNIT, RESTING_PRICE, client_order_id=next_client_order_id(B)
    )
    long_venue.watch(VenueOptions())

    await long_venue.cancel_orders_for_symbol(BTC)

    assert [
        (arrival.kind, arrival.tag, arrival.steps, arrival.call, arrival.judged_as)
        for arrival in long_venue.arrivals
    ] == [
        (OrderKind.CANCEL, A, STEPS_PER_UNIT, 1, 1),
        (OrderKind.CANCEL, B, 2 * STEPS_PER_UNIT, 1, 2),
    ]
    assert await long_venue.get_open_orders([BTC]) == []


async def test_a_cancel_without_free_margin(long_venue):
    resting = await long_venue.place_limit_order(
        BTC, BUY, UNIT, RESTING_PRICE, client_order_id=next_client_order_id(B)
    )
    long_venue.watch(VenueOptions(no_free_margin=True))

    await long_venue.cancel_order_by_id(BTC, resting.order_id)

    assert long_venue.refusals == []
    assert await long_venue.get_open_orders([BTC]) == []


async def test_the_position_taken_off_before_the_first_order_arrives(long_venue):
    long_venue.watch(VenueOptions(position_gone_before_first_order=True))

    with pytest.raises(ExchangeRecoverableError, match=NO_POSITION_REFUSAL):
        await long_venue.place_market_order(
            BTC, SELL, UNIT, reduce_only=True, client_order_id=next_client_order_id(A)
        )

    assert long_venue.outside_closes == [
        OutsideClose(symbol=BTC, steps=2 * STEPS_PER_UNIT)
    ]
    assert [arrival.held_steps for arrival in long_venue.arrivals] == [0]


async def test_a_flat_symbol_left_as_it_is_before_the_first_order(venue):
    venue.watch(VenueOptions(position_gone_before_first_order=True))

    await venue.place_market_order(
        BTC, BUY, UNIT, client_order_id=next_client_order_id(A)
    )

    assert venue.outside_closes == []
    assert await _held_steps(venue) == STEPS_PER_UNIT


async def test_a_cancel_naming_no_resting_order(long_venue):
    with pytest.raises(ExchangeRecoverableError):
        await long_venue.cancel_order_by_id(BTC, "no such order")

    assert long_venue.arrivals == []


async def test_the_position_taken_off_once_in_a_cycle(long_venue):
    long_venue.watch(VenueOptions(position_gone_before_first_order=True))
    await long_venue.place_market_order(
        BTC, BUY, UNIT, client_order_id=next_client_order_id(A)
    )

    await long_venue.place_market_order(
        BTC, BUY, UNIT, client_order_id=next_client_order_id(A)
    )

    assert len(long_venue.outside_closes) == 1
    assert await _held_steps(long_venue) == 2 * STEPS_PER_UNIT


async def test_each_order_names_the_booking_its_venue_fields_carry(long_venue):
    await long_venue.place_market_order(
        BTC,
        SELL,
        UNIT,
        reduce_only=True,
        client_order_id=next_client_order_id(A),
        params=FIRST_BOOKING,
    )
    await long_venue.place_orders(
        [
            OrderRequest(
                symbol=BTC,
                side=BUY,
                quantity=UNIT,
                limit_price=RESTING_PRICE,
                client_order_id=next_client_order_id(B),
                params=SECOND_BOOKING,
            )
        ]
    )

    assert [arrival.booking for arrival in long_venue.arrivals] == [
        "first booking",
        "second booking",
    ]


async def test_a_cancel_names_the_booking_of_the_order_it_cancels(long_venue):
    resting = await long_venue.place_limit_order(
        BTC,
        BUY,
        UNIT,
        RESTING_PRICE,
        client_order_id=next_client_order_id(B),
        params=FIRST_BOOKING,
    )
    long_venue.watch(VenueOptions())

    await long_venue.cancel_order_by_id(BTC, resting.order_id)

    assert [(arrival.kind, arrival.booking) for arrival in long_venue.arrivals] == [
        (OrderKind.CANCEL, "first booking")
    ]


async def test_an_order_carrying_a_stop_loss_and_a_take_profit(venue):
    await venue.place_market_order(
        BTC,
        BUY,
        UNIT,
        stop_loss=StopLoss(trigger_price=RESTING_PRICE),
        take_profit=TakeProfit(trigger_price=TAKE_PROFIT_PRICE),
        client_order_id=next_client_order_id(A),
    )

    assert [(arrival.stop_loss, arrival.take_profit) for arrival in venue.arrivals] == [
        (RESTING_PRICE, TAKE_PROFIT_PRICE)
    ]


async def test_a_stop_loss_and_a_take_profit_set_on_the_position(venue):
    await venue.place_market_order(
        BTC,
        BUY,
        2 * UNIT,
        take_profit=TakeProfit(trigger_price=2 * TAKE_PROFIT_PRICE),
        client_order_id=next_client_order_id(A),
    )
    venue.watch(VenueOptions())

    await venue.update_position_stop_loss(
        BTC, RESTING_PRICE, client_order_id=next_client_order_id(A)
    )
    await venue.update_position_take_profit(
        BTC, TAKE_PROFIT_PRICE, client_order_id=next_client_order_id(A)
    )

    assert [
        (
            arrival.kind,
            arrival.side,
            arrival.steps,
            arrival.stop_loss,
            arrival.take_profit,
            arrival.judged_as,
        )
        for arrival in venue.arrivals
    ] == [
        (
            OrderKind.POSITION_STOP_LOSS,
            SELL,
            2 * STEPS_PER_UNIT,
            RESTING_PRICE,
            None,
            1,
        ),
        (
            OrderKind.POSITION_TAKE_PROFIT,
            SELL,
            2 * STEPS_PER_UNIT,
            None,
            TAKE_PROFIT_PRICE,
            2,
        ),
    ]


async def test_a_resting_order_a_later_candle_fills(long_venue):
    await long_venue.place_limit_order(
        BTC,
        SELL,
        UNIT,
        TAKE_PROFIT_PRICE,
        reduce_only=True,
        client_order_id=next_client_order_id(A),
        params=FIRST_BOOKING,
    )

    play_candle(long_venue, 1, TAKE_PROFIT_PRICE)

    assert long_venue.candle_fills() == [
        CandleFill(
            symbol=BTC, side=SELL, steps=STEPS_PER_UNIT, tag=A, booking="first booking"
        )
    ]
    assert await _held_steps(long_venue) == STEPS_PER_UNIT


async def test_a_candle_that_leaves_a_resting_order_short_of_its_price(long_venue):
    await long_venue.place_limit_order(
        BTC,
        SELL,
        UNIT,
        TAKE_PROFIT_PRICE,
        reduce_only=True,
        client_order_id=next_client_order_id(A),
    )

    play_candle(long_venue, 1)

    assert long_venue.candle_fills() == []


@pytest.mark.parametrize(
    ("held_units", "units", "answer"),
    [
        pytest.param(0, 1, NO_POSITION_REFUSAL, id="on a flat symbol"),
        pytest.param(2, 3, ABOVE_POSITION_REFUSAL, id="larger than the long it closes"),
    ],
)
async def test_a_reduce_only_limit_the_position_cannot_take(
    venue, held_units, units, answer
):
    await _hold(venue, held_units)

    with pytest.raises(ExchangeRecoverableError, match=answer):
        await venue.place_limit_order(
            BTC,
            SELL,
            units * UNIT,
            TAKE_PROFIT_PRICE,
            reduce_only=True,
            client_order_id=next_client_order_id(A),
        )

    assert await venue.get_open_orders([BTC]) == []


@pytest.mark.parametrize(
    ("held_units", "units"),
    [
        pytest.param(0, 1, id="on a flat symbol"),
        pytest.param(2, 3, id="larger than the long it closes"),
    ],
)
async def test_a_reduce_only_trigger_rests_unjudged(venue, held_units, units):
    await _hold(venue, held_units)
    venue.watch(VenueOptions())

    await venue.place_market_order(
        BTC,
        SELL,
        units * UNIT,
        reduce_only=True,
        trigger_price=TAKE_PROFIT_PRICE,
        client_order_id=next_client_order_id(A),
    )

    assert venue.refusals == []
    assert len(await venue.get_open_orders([BTC])) == 1


async def test_a_reduce_only_limit_beside_reduce_only_limits_covering_the_position(
    long_venue,
):
    await _rest_reduce_only_sells(long_venue, FIRST_BOOKING, SECOND_BOOKING)
    long_venue.watch(LOCKED)

    await long_venue.place_limit_order(
        BTC,
        SELL,
        UNIT,
        TAKE_PROFIT_PRICE,
        reduce_only=True,
        client_order_id=next_client_order_id(B),
    )

    assert long_venue.released == [
        ReleasedOrder(
            symbol=BTC, side=SELL, steps=STEPS_PER_UNIT, tag=A, booking="first booking"
        )
    ]
    assert len(await long_venue.get_open_orders([BTC])) == 2


async def test_a_reduce_only_market_order_beside_reduce_only_limits_covering_the_position(
    long_venue,
):
    await _rest_reduce_only_sells(long_venue, FIRST_BOOKING, SECOND_BOOKING)
    long_venue.watch(LOCKED)

    await long_venue.place_market_order(
        BTC, SELL, UNIT, reduce_only=True, client_order_id=next_client_order_id(B)
    )

    assert [order.booking for order in long_venue.released] == ["first booking"]
    assert await _held_steps(long_venue) == STEPS_PER_UNIT
    assert len(await long_venue.get_open_orders([BTC])) == 1


async def test_two_reduce_only_market_orders_in_flight_together_under_the_lock(
    long_venue,
):
    await _rest_reduce_only_sells(long_venue, FIRST_BOOKING, SECOND_BOOKING)
    long_venue.watch(LOCKED)

    answers = await asyncio.gather(
        long_venue.place_market_order(
            BTC, SELL, UNIT, reduce_only=True, client_order_id=next_client_order_id(A)
        ),
        long_venue.place_market_order(
            BTC, SELL, UNIT, reduce_only=True, client_order_id=next_client_order_id(B)
        ),
        return_exceptions=True,
    )

    assert isinstance(answers[1], ExchangeRecoverableError)
    assert long_venue.refusals == [
        Refusal(long_venue.arrivals[1], RefusalReason.LOCKED, NO_ORDER_ANSWER)
    ]
    assert len(long_venue.released) == 1
    assert await _held_steps(long_venue) == STEPS_PER_UNIT


async def test_a_resting_reduce_only_trigger_holds_nothing_back(venue):
    await _hold(venue, 1)
    await venue.place_market_order(
        BTC,
        SELL,
        UNIT,
        reduce_only=True,
        trigger_price=TAKE_PROFIT_PRICE,
        client_order_id=next_client_order_id(A),
    )
    venue.watch(LOCKED)

    await venue.place_limit_order(
        BTC,
        SELL,
        UNIT,
        TAKE_PROFIT_PRICE,
        reduce_only=True,
        client_order_id=next_client_order_id(B),
    )

    assert venue.released == []
    assert len(await venue.get_open_orders([BTC])) == 2


async def test_without_the_lock_resting_reduce_only_limits_hold_nothing_back(
    long_venue,
):
    await _rest_reduce_only_sells(long_venue, FIRST_BOOKING, SECOND_BOOKING)
    long_venue.watch(VenueOptions())

    await long_venue.place_limit_order(
        BTC,
        SELL,
        UNIT,
        TAKE_PROFIT_PRICE,
        reduce_only=True,
        client_order_id=next_client_order_id(B),
    )

    assert long_venue.released == []
    assert len(await long_venue.get_open_orders([BTC])) == 3


async def test_each_read_of_the_positions_is_counted(long_venue):
    await long_venue.get_open_positions([BTC])
    await long_venue.get_open_positions([BTC])

    assert long_venue.position_reads == 2


async def test_positions_the_venue_cannot_read(long_venue):
    long_venue.watch(VenueOptions(positions_unreadable=True))

    with pytest.raises(ExchangeRecoverableError, match=POSITION_READ_REFUSAL):
        await long_venue.get_open_positions([BTC])


async def test_each_read_of_a_fill_is_counted(venue):
    placed = await venue.place_market_order(
        BTC, BUY, UNIT, client_order_id=next_client_order_id(A)
    )

    await placed.get_fill()
    await placed.get_fill()

    assert venue.fill_reads == {placed.order_id: 2}


async def test_the_fills_of_an_unreported_order_are_left_out_of_the_executions(venue):
    await venue.place_market_order(
        BTC, BUY, UNIT, client_order_id=next_client_order_id(UNREPORTED)
    )
    await venue.place_market_order(
        BTC, BUY, UNIT, client_order_id=next_client_order_id(A)
    )

    executions = await venue.get_executions_since(FIRST_OPEN, [BTC])

    assert [tag_of(execution.client_order_id) for execution in executions] == [A]
    assert await _held_steps(venue) == 2 * STEPS_PER_UNIT


async def test_a_venue_trading_under_a_minimum_order_value():
    strict_venue = new_strict_venue(MINIMUM_ORDER_VALUE)

    instrument = await strict_venue.get_instrument(BTC)

    assert instrument.minimum_order_value == MINIMUM_ORDER_VALUE


async def test_a_market_order_on_eth_fills_at_the_candle_played(venue):
    await venue.place_market_order(
        ETH, BUY, UNIT, client_order_id=next_client_order_id(A)
    )

    held = await venue.get_open_positions([ETH])
    assert position_steps(held.get(ETH)) == STEPS_PER_UNIT


async def test_a_reduce_only_order_scripted_to_be_refused_under_the_lock(long_venue):
    await _rest_reduce_only_sells(long_venue, FIRST_BOOKING, SECOND_BOOKING)
    long_venue.watch(VenueOptions(answers={B: Answer.REFUSED}, locks_position=True))

    with pytest.raises(InsufficientMarginError):
        await long_venue.place_market_order(
            BTC, SELL, UNIT, reduce_only=True, client_order_id=next_client_order_id(B)
        )

    assert long_venue.released == []


async def _hold(venue: StrictVenue, units: int) -> None:
    if units:
        side = OrderSide.BUY if units > 0 else OrderSide.SELL
        await venue.place_market_order(
            BTC, side, abs(units) * UNIT, client_order_id=next_client_order_id(A)
        )


async def _held_steps(venue: StrictVenue) -> StepCount:
    held = await venue.get_open_positions([BTC])
    return position_steps(held.get(BTC))


async def _rest_reduce_only_sells(
    venue: StrictVenue, *bookings: dict[str, dict[str, str]]
) -> None:
    for booking in bookings:
        await venue.place_limit_order(
            BTC,
            SELL,
            UNIT,
            TAKE_PROFIT_PRICE,
            reduce_only=True,
            client_order_id=next_client_order_id(A),
            params=booking,
        )
