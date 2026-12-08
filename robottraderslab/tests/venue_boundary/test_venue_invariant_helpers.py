from dataclasses import replace

import pytest
from test_batched_exits_at_the_venue import B3
from venue_double_helpers import (
    BTC,
    BUY,
    ETH,
    SELL,
    Answer,
    Arrival,
    CandleFill,
    OrderKind,
    OrderSide,
    Refusal,
    RefusalReason,
    ReleasedOrder,
    VenueOptions,
)
from venue_invariant_helpers import (
    assert_conserved,
    assert_end_state,
    assert_invariants_of_one_run,
    assert_listing_ends_alike,
    assert_listing_independent,
    assert_nothing_plain_could_reduce,
    assert_parity,
    assert_plain_exits_whole,
)
from venue_scenario_helpers import (
    PLAIN,
    REDUCE_ONLY,
    STEPS_PER_UNIT,
    A,
    B,
    EndState,
    Outcome,
    Scenario,
    exits,
    market_entry,
    resting_exit,
)

from robottraderslab.strategies import PositionSide

TWO_ENTRIES = Scenario(
    held={},
    bookings=(market_entry(A, BUY, 1), market_entry(B, BUY, 1)),
    end=EndState(shares={A: 1, B: 1}, venue=2),
)
A_LONG_3_EXITING_2 = Scenario(held={A: 3}, bookings=(exits(A, 2),))
A_BUYING_1_THEN_2 = Scenario(
    held={},
    bookings=(market_entry(A, BUY, 1), market_entry(A, BUY, 2)),
)
THREE_BUYS_THE_LAST_AFTER_NOTHING = Scenario(
    held={},
    bookings=(
        market_entry(A, BUY, 1),
        market_entry(A, BUY, 1),
        market_entry(A, BUY, 2, after=()),
    ),
)
A_SHORT_3_EXITING_2 = Scenario(held={A: -3}, bookings=(exits(A, 2),))
A_REDUCE_ONLY_SELL_REFUSED = Arrival(
    symbol=BTC,
    side=SELL,
    steps=2 * STEPS_PER_UNIT,
    reduce_only=True,
    kind=OrderKind.MARKET,
    tag=A,
    call=1,
    held_steps=3 * STEPS_PER_UNIT,
    judged_as=1,
    judged_held_steps=0,
)
A_RESTING_SELL_FILLED = CandleFill(
    symbol=BTC, side=SELL, steps=STEPS_PER_UNIT, tag=A, booking="#1 1d-a exit"
)
A_TAKE_PROFIT_RELEASED = ReleasedOrder(
    symbol=BTC, side=SELL, steps=STEPS_PER_UNIT, tag=A, booking="opening"
)
A_PLAIN_SELL_REFUSED_FOR_MARGIN = replace(
    A_REDUCE_ONLY_SELL_REFUSED,
    reduce_only=False,
    held_steps=0,
    judged_held_steps=3 * STEPS_PER_UNIT,
)


async def test_every_listing_ending_alike():
    await assert_listing_independent(TWO_ENTRIES, _ends_holding_both)


async def test_a_listing_ending_apart():
    with pytest.raises(AssertionError, match="depends on the booking order"):
        await assert_listing_independent(TWO_ENTRIES, _ends_holding_the_first_booked)


def test_an_exit_moving_the_venue_beyond_what_it_booked():
    scenario = Scenario(
        held={A: 3},
        bookings=(exits(A, 2),),
        end=EndState(shares={A: 1}, venue=1),
    )
    sold_three = Arrival(
        symbol=BTC,
        side=SELL,
        steps=3 * STEPS_PER_UNIT,
        reduce_only=True,
        kind=OrderKind.MARKET,
        tag=A,
        call=1,
        held_steps=3 * STEPS_PER_UNIT,
        judged_as=1,
        judged_held_steps=3 * STEPS_PER_UNIT,
    )
    outcome = replace(_outcome_holding({A: 0}), arrivals=(sold_three,))

    with pytest.raises(
        AssertionError, match=f"above the {2 * STEPS_PER_UNIT} its exits booked"
    ):
        assert_conserved(scenario, outcome)


def test_a_hand_written_scenario_stating_no_end():
    with pytest.raises(AssertionError, match="states no end"):
        assert_end_state(A_LONG_3_EXITING_2, _outcome_holding({A: 3}))


@pytest.mark.parametrize(
    ("scenario", "held_after", "expected_units"),
    [
        pytest.param(A_LONG_3_EXITING_2, 2, 1, id="long"),
        pytest.param(A_SHORT_3_EXITING_2, -2, -1, id="short"),
    ],
)
def test_a_plain_exit_executed_in_part(scenario, held_after, expected_units):
    with pytest.raises(
        AssertionError, match=f"expected {expected_units * STEPS_PER_UNIT}"
    ):
        assert_plain_exits_whole(scenario, _outcome_holding({A: held_after}))


def test_a_plain_exit_executed_whole():
    assert_plain_exits_whole(A_LONG_3_EXITING_2, _outcome_holding({A: 1}))


def test_a_reduce_only_exit_executed_in_part():
    scenario = replace(
        A_LONG_3_EXITING_2, bookings=(exits(A, 2, reduce_only=REDUCE_ONLY),)
    )

    assert_plain_exits_whole(scenario, _outcome_holding({A: 2}))


@pytest.mark.parametrize(
    "venue",
    [
        pytest.param(VenueOptions(no_free_margin=True), id="no free margin"),
        pytest.param(
            VenueOptions(position_gone_before_first_order=True),
            id="the position taken off",
        ),
        pytest.param(
            VenueOptions(answers={B: Answer.REFUSED}), id="an entry refused for margin"
        ),
    ],
)
def test_a_plain_exit_executed_in_part_on_a_venue_refusing_or_cutting(venue):
    scenario = replace(A_LONG_3_EXITING_2, venue=venue)

    assert_plain_exits_whole(scenario, _outcome_holding({A: 2}))


def test_the_same_orders_of_a_profile_arriving_in_another_order():
    backtest = _outcome_sending((BUY, 1, PLAIN), (BUY, 2, PLAIN))
    live = _outcome_sending((BUY, 2, PLAIN), (BUY, 1, PLAIN))

    with pytest.raises(AssertionError, match="the backtest delivered"):
        assert_parity(A_BUYING_1_THEN_2, backtest, live)


def test_a_plain_remainder_arriving_ahead_of_its_reduce_only_part():
    backtest = _outcome_sending((SELL, 1, REDUCE_ONLY), (SELL, 1, PLAIN))
    live = _outcome_sending((SELL, 1, PLAIN), (SELL, 1, REDUCE_ONLY))

    with pytest.raises(AssertionError, match="the backtest delivered"):
        assert_parity(B3, backtest, live)


def test_like_orders_of_two_bookings_arriving_in_another_order():
    first, second = _outcome_sending((BUY, 1, PLAIN), (BUY, 1, PLAIN)).arrivals
    backtest = _outcome_sending()
    backtest_arrivals = (
        replace(first, booking="#1 1d-a entry"),
        replace(second, booking="#2 1d-a entry"),
    )

    with pytest.raises(AssertionError, match="the backtest delivered"):
        assert_parity(
            THREE_BUYS_THE_LAST_AFTER_NOTHING,
            replace(backtest, arrivals=backtest_arrivals),
            replace(backtest, arrivals=backtest_arrivals[::-1]),
        )


@pytest.mark.parametrize(
    "changed",
    [
        pytest.param({"price": 111.0}, id="resting at another price"),
        pytest.param({"stop_loss": 89.0}, id="carrying another stop-loss"),
        pytest.param({"take_profit": 112.0}, id="carrying another take-profit"),
    ],
)
def test_an_order_arriving_with_other_prices(changed):
    (resting,) = _outcome_sending((SELL, 1, REDUCE_ONLY)).arrivals
    backtest = replace(
        _outcome_sending(),
        arrivals=(replace(resting, price=110.0, stop_loss=90.0, take_profit=120.0),),
    )
    live = replace(
        backtest,
        arrivals=tuple(replace(arrival, **changed) for arrival in backtest.arrivals),
    )

    with pytest.raises(AssertionError, match="the backtest delivered"):
        assert_parity(A_LONG_3_EXITING_2, backtest, live)


def test_the_lock_releasing_another_order():
    backtest = replace(_outcome_sending(), released=(A_TAKE_PROFIT_RELEASED,))

    with pytest.raises(AssertionError, match="under the lock"):
        assert_parity(A_LONG_3_EXITING_2, backtest, _outcome_sending())


def test_the_later_candles_filling_another_order():
    backtest = replace(_outcome_sending(), candle_fills=(A_RESTING_SELL_FILLED,))

    with pytest.raises(AssertionError, match="later candles filled"):
        assert_parity(A_LONG_3_EXITING_2, backtest, _outcome_sending())


def test_another_order_of_a_profile_delivered():
    backtest = _outcome_sending((BUY, 1, PLAIN), (BUY, 2, PLAIN))
    live = _outcome_sending((BUY, 1, PLAIN), (BUY, 1, PLAIN))

    with pytest.raises(AssertionError, match="the backtest delivered"):
        assert_parity(A_BUYING_1_THEN_2, backtest, live)


async def test_a_listing_ending_apart_from_the_scenario():
    listed = replace(TWO_ENTRIES, bookings=TWO_ENTRIES.bookings[::-1])

    with pytest.raises(AssertionError, match="depends on the booking order"):
        await assert_listing_ends_alike(
            TWO_ENTRIES,
            listed,
            _outcome_holding({A: 1}),
            _ends_holding_the_first_booked,
        )


async def test_a_listing_of_the_scenario_itself():
    await assert_listing_ends_alike(
        TWO_ENTRIES, TWO_ENTRIES, _outcome_holding({A: 1}), _never_run
    )


def test_a_reduce_only_exit_refused_once_the_position_is_taken_off():
    scenario = replace(
        A_LONG_3_EXITING_2, venue=VenueOptions(position_gone_before_first_order=True)
    )
    outcome = _outcome_refusing(A_REDUCE_ONLY_SELL_REFUSED, RefusalReason.POSITION)

    assert_invariants_of_one_run(scenario, outcome)


def test_a_reduce_only_exit_refused_with_the_position_in_place():
    outcome = _outcome_refusing(A_REDUCE_ONLY_SELL_REFUSED, RefusalReason.POSITION)

    with pytest.raises(AssertionError, match="the venue refused"):
        assert_invariants_of_one_run(A_LONG_3_EXITING_2, outcome)


def test_a_reducing_exit_refused_for_margin_without_free_margin():
    scenario = replace(A_LONG_3_EXITING_2, venue=VenueOptions(no_free_margin=True))
    outcome = _outcome_refusing(A_PLAIN_SELL_REFUSED_FOR_MARGIN, RefusalReason.MARGIN)

    with pytest.raises(AssertionError, match="reduced its position when judged"):
        assert_invariants_of_one_run(scenario, outcome)


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(
            replace(A_LONG_3_EXITING_2, venue=VenueOptions(positions_unreadable=True)),
            id="positions the venue cannot read",
        ),
        pytest.param(
            replace(A_LONG_3_EXITING_2, unreported=1), id="a symbol left unanchored"
        ),
        pytest.param(
            replace(A_LONG_3_EXITING_2, restricted_to_exits=True),
            id="a symbol restricted to exits",
        ),
        pytest.param(
            replace(
                A_LONG_3_EXITING_2,
                bookings=(resting_exit(A, PositionSide.LONG, 2, reduce_only=PLAIN),),
            ),
            id="a resting exit",
        ),
    ],
)
def test_a_plain_exit_the_engine_caps_or_leaves_resting(scenario):
    assert_plain_exits_whole(scenario, _outcome_holding({A: 3}))


def test_a_reduce_only_exit_refused_on_positions_the_venue_cannot_read():
    scenario = replace(
        A_LONG_3_EXITING_2, venue=VenueOptions(positions_unreadable=True)
    )
    outcome = _outcome_refusing(A_REDUCE_ONLY_SELL_REFUSED, RefusalReason.POSITION)

    assert_invariants_of_one_run(scenario, outcome)


def test_a_plain_limit_exit_arriving_on_the_position_it_closes():
    plain_limit = replace(
        A_REDUCE_ONLY_SELL_REFUSED, reduce_only=False, kind=OrderKind.LIMIT
    )
    outcome = replace(_outcome_holding({A: 3}), arrivals=(plain_limit,))

    assert_nothing_plain_could_reduce(A_LONG_3_EXITING_2, outcome)


def test_an_exit_on_eth_moving_eth_beyond_what_the_btc_exits_booked():
    sold_three_of_eth = replace(
        A_REDUCE_ONLY_SELL_REFUSED,
        symbol=ETH,
        steps=3 * STEPS_PER_UNIT,
        judged_held_steps=3 * STEPS_PER_UNIT,
    )
    outcome = replace(_outcome_holding({A: 1}), arrivals=(sold_three_of_eth,))

    assert_conserved(A_LONG_3_EXITING_2, outcome)


async def _ends_holding_both(scenario: Scenario) -> Outcome:
    return _outcome_holding({A: 1, B: 1})


async def _ends_holding_the_first_booked(scenario: Scenario) -> Outcome:
    return _outcome_holding({scenario.bookings[0].tag: 1})


def _outcome_holding(units: dict[str, int]) -> Outcome:
    return Outcome(
        arrivals=(),
        refusals=(),
        shares={tag: held * STEPS_PER_UNIT for tag, held in units.items()},
        unowned_steps=0,
        venue_steps=sum(units.values()) * STEPS_PER_UNIT,
        records=(),
        fills=(),
        outside_closes=(),
        open_orders=(),
        candle_fills=(),
        released=(),
        eth_venue_steps=0,
        position_reads=0,
        fill_reads={},
        notified=(),
    )


def _outcome_sending(*sends: tuple[OrderSide, int, bool]) -> Outcome:
    return replace(
        _outcome_holding({A: 3}),
        arrivals=tuple(
            Arrival(
                symbol=BTC,
                side=side,
                steps=units * STEPS_PER_UNIT,
                reduce_only=reduce_only,
                kind=OrderKind.MARKET,
                tag=A,
                call=call,
                held_steps=0,
            )
            for call, (side, units, reduce_only) in enumerate(sends, start=1)
        ),
    )


async def _never_run(scenario: Scenario) -> Outcome:
    raise AssertionError("the listing of the scenario itself was run")


def _outcome_refusing(arrival: Arrival, reason: RefusalReason) -> Outcome:
    return replace(
        _outcome_holding({A: 3}),
        arrivals=(arrival,),
        refusals=(Refusal(arrival=arrival, reason=reason, answer="refused"),),
    )
