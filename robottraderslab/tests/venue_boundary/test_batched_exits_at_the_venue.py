import logging
import re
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
    assert_conserved,
    assert_end_state,
    assert_no_reducing_order_refused,
    assert_nothing_plain_could_reduce,
    assert_parity,
    assert_precedences,
    assert_sends,
)
from venue_scenario_helpers import (
    PLAIN,
    REDUCE_ONLY,
    UNIT,
    A,
    B,
    Batch,
    C,
    EndState,
    Scenario,
    booking_order,
    exits,
    market_entry,
    reorderings,
    run_in_backtest,
    run_in_live_cycles,
)

MARKET = OrderKind.MARKET
B_ENTRY = "b entry"
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")

B1 = Scenario(
    held={A: 1, C: 2},
    bookings=(
        market_entry(B, SELL, 1),
        Batch(orders=(exits(A, 1), exits(C, 2))),
    ),
    end=EndState(shares={A: 0, B: -1, C: 0}, venue=-1),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, MARKET),),
        B: ((SELL, 1, PLAIN, MARKET),),
        C: ((SELL, 2, REDUCE_ONLY, MARKET),),
    },
    precedences=((A, B), (C, B)),
)
B2 = replace(
    B1,
    bookings=(Batch(orders=(market_entry(B, SELL, 1), exits(A, 1), exits(C, 2))),),
)
B2_WITHOUT_FREE_MARGIN = replace(
    B2,
    venue=VenueOptions(no_free_margin=True),
    end=EndState(shares={A: 0, B: 0, C: 0}, venue=0),
)
B3 = Scenario(
    held={A: 3},
    bookings=(
        market_entry(B, SELL, 2, label=B_ENTRY),
        Batch(orders=(exits(A, 2), market_entry(C, BUY, 1)), after=(B_ENTRY,)),
    ),
    end=EndState(shares={A: 1, B: -2, C: 1}, venue=0),
)
B3_ENTRY_REFUSED = replace(
    B3,
    venue=VenueOptions(answers={B: Answer.REFUSED}),
    end=EndState(shares={A: 1, B: 0, C: 1}, venue=2),
)
B4 = Scenario(
    held={A: 1, B: -1},
    bookings=(Batch(orders=(exits(A, 1), exits(B, 1))),),
    end=EndState(shares={A: 0, B: 0}, venue=0),
)
B4_WITHOUT_FREE_MARGIN = replace(
    B4,
    venue=VenueOptions(no_free_margin=True),
    end=EndState(shares={A: 1, B: -1}, venue=0),
)
B5_FLAT = Scenario(
    held={A: 2, B: -1, C: -1},
    bookings=(Batch(orders=(exits(A, 2), exits(B, 1), exits(C, 1))),),
    end=EndState(shares={A: 0, B: 0, C: 0}, venue=0),
)
B5_LONG = replace(
    B5_FLAT,
    held={A: 3, B: -1, C: -1},
    bookings=(Batch(orders=(exits(A, 3), exits(B, 1), exits(C, 1))),),
)
B6_POSITION_GONE = Scenario(
    held={A: 3, B: -1},
    bookings=(Batch(orders=(exits(A, 3), market_entry(C, BUY, 1))),),
    end=EndState(shares={A: 0, B: 0, C: 1}, venue=1),
    sends={
        A: ((SELL, 2, REDUCE_ONLY, MARKET),),
        C: ((BUY, 1, PLAIN, MARKET),),
    },
    venue=VenueOptions(position_gone_before_first_order=True),
)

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


def _every_listing(scenario: Scenario, name: str) -> list[tuple[Scenario, str]]:
    return [
        (listed, f"{name} booked {booking_order(listed)}")
        for listed in (scenario, *reorderings(scenario))
    ]


B3_FILLED = [(B3, "B3 b's entry filled")]
B4_WITHOUT_FREE_MARGIN_LISTINGS = _every_listing(
    B4_WITHOUT_FREE_MARGIN, "B4 without free margin"
)
B6_POSITION_GONE_LISTINGS = _every_listing(
    B6_POSITION_GONE, "B6 the position gone before the batch"
)
LISTINGS_MAIN_DELIVERS = [
    *_every_listing(B1, "B1"),
    *_every_listing(B2, "B2"),
    (B2_WITHOUT_FREE_MARGIN, "B2 without free margin"),
    (B3_ENTRY_REFUSED, "B3 b's entry refused for margin"),
    *_every_listing(B4, "B4"),
    *_every_listing(B5_FLAT, "B5 on a flat venue"),
    *_every_listing(B5_LONG, "B5 on a venue long 1"),
]
SCENARIOS = [
    pytest.param(scenario, id=name)
    for scenario, name in [
        *LISTINGS_MAIN_DELIVERS,
        *B3_FILLED,
        *B4_WITHOUT_FREE_MARGIN_LISTINGS,
        *B6_POSITION_GONE_LISTINGS,
    ]
]


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", SCENARIOS)
async def test_every_profile_ends_as_booked(scenario, run, outcomes):
    outcome = await outcomes.of(scenario, run)

    assert_end_state(scenario, outcome)
    assert_sends(scenario, outcome)
    assert_precedences(scenario, outcome)
    assert_conserved(scenario, outcome)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(
    "scenario",
    [
        *[
            pytest.param(scenario, id=name)
            for scenario, name in [
                *LISTINGS_MAIN_DELIVERS,
                *B4_WITHOUT_FREE_MARGIN_LISTINGS,
            ]
        ],
        *[pytest.param(scenario, id=name) for scenario, name in B3_FILLED],
    ],
)
async def test_no_plain_exit_meets_a_position_it_closes(scenario, run, outcomes):
    outcome = await outcomes.of(scenario, run)

    assert_nothing_plain_could_reduce(scenario, outcome)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(
    "scenario",
    [
        *[
            pytest.param(scenario, id=name)
            for scenario, name in [*LISTINGS_MAIN_DELIVERS, *B3_FILLED]
        ],
        *[
            pytest.param(scenario, id=name)
            for scenario, name in B4_WITHOUT_FREE_MARGIN_LISTINGS
        ],
    ],
)
async def test_no_order_that_reduces_the_venue_is_refused(scenario, run, outcomes):
    outcome = await outcomes.of(scenario, run)

    assert_no_reducing_order_refused(scenario, outcome)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(
    "scenario",
    [pytest.param(scenario, id=name) for scenario, name in B6_POSITION_GONE_LISTINGS],
)
async def test_a_member_refused_once_the_position_is_gone_holds_its_remainder_back(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert [
        A in record.getMessage()
        for record in outcome.records
        if record.levelno >= logging.ERROR
    ] == [True]
    assert [
        (A in record.getMessage(), _states_units(record.getMessage(), 1))
        for record in outcome.records
        if record.levelno == logging.WARNING
    ] == [(True, True)]


@pytest.mark.parametrize("judging", list(Judging))
@pytest.mark.parametrize("scenario", SCENARIOS)
async def test_the_backtest_and_the_live_cycle_deliver_the_same(
    scenario, judging, outcomes
):
    backtest = await outcomes.of(scenario, run_in_backtest)
    live = await outcomes.of(scenario, LIVE_CYCLES[judging])

    assert_parity(scenario, backtest, live)


def _states_units(message: str, units: int) -> bool:
    return units * UNIT in {float(number) for number in NUMBER.findall(message)}
