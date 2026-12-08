from dataclasses import replace
from functools import partial

import pytest
from venue_double_helpers import (
    BUY,
    SELL,
    Answer,
    Judging,
    OrderKind,
    VenueOptions,
)
from venue_invariant_helpers import (
    assert_listing_independent,
    assert_no_reducing_order_refused,
    assert_parity,
    assert_refused_exits_logged_at_error,
    assert_scenario_delivered,
)
from venue_scenario_helpers import (
    PLAIN,
    REDUCE_ONLY,
    UNIT,
    A,
    B,
    C,
    EndState,
    Scenario,
    booking_order,
    closes,
    market_entry,
    reorderings,
    run_in_backtest,
    run_in_live_cycles,
    waiting_on_nothing,
)

from robottraderslab.strategies import tag_of

MARKET = OrderKind.MARKET

T1 = Scenario(
    held={A: 2},
    bookings=(closes(A),),
    end=EndState(shares={A: 0}, venue=0),
    sends={A: ((SELL, 2, REDUCE_ONLY, MARKET),)},
)
T2 = Scenario(
    held={A: 1, C: 2},
    bookings=(closes(A), closes(C)),
    end=EndState(shares={A: 0, C: 0}, venue=0),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, MARKET),),
        C: ((SELL, 2, REDUCE_ONLY, MARKET),),
    },
)
T3 = Scenario(
    held={A: 3, B: -1},
    bookings=(closes(A),),
    end=EndState(shares={A: 0, B: -1}, venue=-1),
    sends={A: ((SELL, 2, REDUCE_ONLY, MARKET), (SELL, 1, PLAIN, MARKET))},
)
T4 = Scenario(
    held={A: 3, B: -1},
    bookings=(closes(A), closes(B)),
    end=EndState(shares={A: 0, B: 0}, venue=0),
)
T5 = Scenario(
    held={A: 1, C: 2},
    bookings=(market_entry(B, SELL, 1), closes(A), closes(C)),
    end=EndState(shares={A: 0, B: -1, C: 0}, venue=-1),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, MARKET),),
        B: ((SELL, 1, PLAIN, MARKET),),
        C: ((SELL, 2, REDUCE_ONLY, MARKET),),
    },
    precedences=((A, B), (C, B)),
)
T6 = replace(
    T5,
    venue=VenueOptions(no_free_margin=True),
    end=EndState(shares={A: 0, B: 0, C: 0}, venue=0),
    sends=None,
    precedences=(),
)
T7 = Scenario(
    held={A: 1, B: -1},
    bookings=(closes(A), closes(B)),
    end=EndState(shares={A: 0, B: 0}, venue=0),
)
T7_WITHOUT_FREE_MARGIN = replace(
    T7,
    venue=VenueOptions(no_free_margin=True),
    end=EndState(shares={A: 1, B: -1}, venue=0),
)
T8 = replace(T5, bookings=tuple(waiting_on_nothing(booking) for booking in T5.bookings))

T1_TIMED_OUT = replace(T1, venue=VenueOptions(answers={A: Answer.GIVES_UP}))

LIVE_CYCLES = {
    Judging.IN_ARRIVAL_ORDER: run_in_live_cycles,
    Judging.IN_REVERSE: partial(run_in_live_cycles, judging=Judging.IN_REVERSE),
}
RUNNERS = [
    pytest.param(run_in_backtest, id="backtest"),
    pytest.param(
        LIVE_CYCLES[Judging.IN_ARRIVAL_ORDER],
        id="live cycles judged in arrival order",
    ),
    pytest.param(LIVE_CYCLES[Judging.IN_REVERSE], id="live cycles judged in reverse"),
]
SCENARIOS_MAIN_DELIVERS = [
    pytest.param(T1, id="T1 a long 2 closes"),
    pytest.param(T2, id="T2 a long 1 and c long 2 close"),
    pytest.param(T3, id="T3 a long 3 closes against b short 1"),
    pytest.param(T4, id="T4 a long 3 and b short 1 close, a first"),
    *[
        pytest.param(reordered, id="T4 a long 3 and b short 1 close, b first")
        for reordered in reorderings(T4)
    ],
    pytest.param(T5, id="T5 b enters short 1, then a and c close"),
    *[
        pytest.param(reordered, id=f"T5 booked {booking_order(reordered)}")
        for reordered in reorderings(T5)
    ],
    pytest.param(T6, id="T6 T5 without free margin"),
    pytest.param(T7, id="T7 a long 1 and b short 1 close, a first"),
    *[
        pytest.param(reordered, id="T7 a long 1 and b short 1 close, b first")
        for reordered in reorderings(T7)
    ],
    pytest.param(T8, id="T8 T5 booked with after=()"),
]
T7_WITHOUT_FREE_MARGIN_LISTINGS = [
    (T7_WITHOUT_FREE_MARGIN, "T7 without free margin, a first"),
    *[
        (reordered, "T7 without free margin, b first")
        for reordered in reorderings(T7_WITHOUT_FREE_MARGIN)
    ],
]
SCENARIOS = [
    *SCENARIOS_MAIN_DELIVERS,
    *[
        pytest.param(scenario, id=name)
        for scenario, name in T7_WITHOUT_FREE_MARGIN_LISTINGS
    ],
]


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", SCENARIOS)
async def test_the_venue_receives_what_lets_every_profile_end_as_booked(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert_scenario_delivered(scenario, outcome)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(
    "scenario",
    [
        *SCENARIOS_MAIN_DELIVERS,
        *[
            pytest.param(scenario, id=name)
            for scenario, name in T7_WITHOUT_FREE_MARGIN_LISTINGS
        ],
    ],
)
async def test_no_order_that_reduces_the_venue_is_refused(scenario, run, outcomes):
    outcome = await outcomes.of(scenario, run)

    assert_no_reducing_order_refused(scenario, outcome)


@pytest.mark.parametrize("judging", list(Judging))
@pytest.mark.parametrize("scenario", SCENARIOS)
async def test_the_backtest_and_the_live_cycle_deliver_the_same(
    scenario, judging, outcomes
):
    backtest = await outcomes.of(scenario, run_in_backtest)
    live = await outcomes.of(scenario, LIVE_CYCLES[judging])

    assert_parity(scenario, backtest, live)


@pytest.mark.looptime
@pytest.mark.parametrize("run", RUNNERS)
async def test_an_exit_filled_then_answered_with_a_timeout(run, outcomes):
    outcome = await outcomes.of(T1_TIMED_OUT, run)

    assert_scenario_delivered(T1_TIMED_OUT, outcome)
    assert_no_reducing_order_refused(T1_TIMED_OUT, outcome)
    assert [arrival.resend for arrival in outcome.arrivals] == [False, True]
    assert [
        (fill.side, fill.quantity)
        for fill in outcome.fills
        if tag_of(fill.client_order_id) == A
    ] == [(BUY, 2 * UNIT), (SELL, 2 * UNIT)]


@pytest.mark.looptime
async def test_a_timed_out_exit_resent_alike_in_the_backtest_and_the_live_cycle(
    outcomes,
):
    backtest = await outcomes.of(T1_TIMED_OUT, run_in_backtest)
    live = await outcomes.of(T1_TIMED_OUT, LIVE_CYCLES[Judging.IN_ARRIVAL_ORDER])

    assert_parity(T1_TIMED_OUT, backtest, live)


@pytest.mark.parametrize("run", RUNNERS)
async def test_an_entry_and_two_exits_end_alike_in_every_booking_order(run):
    await assert_listing_independent(T5, run)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(scenario, id=name)
        for scenario, name in T7_WITHOUT_FREE_MARGIN_LISTINGS
    ],
)
async def test_an_exit_the_venue_refuses(scenario, run, outcomes):
    outcome = await outcomes.of(scenario, run)

    assert_refused_exits_logged_at_error(scenario, outcome)
