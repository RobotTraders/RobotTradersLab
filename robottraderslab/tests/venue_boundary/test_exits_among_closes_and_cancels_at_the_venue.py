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
    assert_invariants_of_one_run,
    assert_listing_independent,
    assert_parity,
    assert_scenario_delivered,
)
from venue_scenario_helpers import (
    PLAIN,
    REDUCE_ONLY,
    TAKE_PROFIT_PRICE,
    A,
    B,
    C,
    Cancel,
    D,
    E,
    EndState,
    Scenario,
    closes_position,
    exits,
    market_entry,
    resting_exit,
    run_in_backtest,
    run_in_live_cycles,
    waiting_on_nothing,
)

from robottraderslab.strategies import PositionSide

MARKET = OrderKind.MARKET
HALF = 0.5
TWO_THIRDS = 2 / 3
LIMIT = OrderKind.LIMIT
LONG = PositionSide.LONG
WHOLE = 1.0
B_ENTRY = "b entry"

EXIT_BEHIND_A_CLOSE_OF_A_SHARE = Scenario(
    held={A: 1, C: 2},
    bookings=(market_entry(B, SELL, 2), closes_position(C, HALF), exits(A, 1)),
    end=EndState(shares={A: 0, B: -2, C: 0.5}, venue=-1.5),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, MARKET),),
        B: ((SELL, 2, PLAIN, MARKET),),
        C: ((SELL, 1.5, REDUCE_ONLY, MARKET),),
    },
    precedences=((C, A), (A, B)),
)
EXIT_OF_WHAT_A_CLOSE_OF_A_SHARE_LEFT = Scenario(
    held={A: 1, C: 2},
    bookings=(closes_position(C, TWO_THIRDS), exits(A, 1)),
    end=EndState(shares={A: 0, C: 0}, venue=0),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, MARKET),),
        C: ((SELL, 2, REDUCE_ONLY, MARKET),),
    },
    precedences=((C, A),),
)
EXIT_BEHIND_ITS_CANCEL_BEHIND_AN_ENTRY_AGAINST_THE_NET = Scenario(
    held={A: 3},
    resting={A: 1},
    bookings=(market_entry(B, SELL, 2), Cancel(tag=A), exits(A, 1)),
    end=EndState(shares={A: 2, B: -2}, venue=0),
    sends={
        A: ((BUY, 1, PLAIN, OrderKind.CANCEL), (SELL, 1, REDUCE_ONLY, MARKET)),
        B: ((SELL, 2, PLAIN, MARKET),),
    },
    precedences=((A, B),),
)
EXIT_BEHIND_A_CLOSE_THAT_FINDS_THE_POSITION_GONE = Scenario(
    held={D: -1, B: -2},
    resting={D: 1},
    bookings=(Cancel(tag=D), closes_position(D, WHOLE), exits(B, 2)),
    end=EndState(shares={B: 0, D: 0}, venue=0),
    sends={D: ((BUY, 1, PLAIN, OrderKind.CANCEL),)},
    venue=VenueOptions(position_gone_before_first_order=True),
)
TAKE_PROFIT_AHEAD_OF_A_CLOSE_OF_THE_WHOLE_POSITION = Scenario(
    held={D: 3, C: -1},
    bookings=(
        resting_exit(D, LONG, 1, after=()),
        exits(C, 1),
        waiting_on_nothing(closes_position(D, WHOLE)),
    ),
    end=EndState(shares={}, venue=0),
    sends={
        C: ((BUY, 1, PLAIN, MARKET),),
        D: ((SELL, 3, REDUCE_ONLY, MARKET),),
    },
)
TAKE_PROFIT_BOOKED_AFTER_NOTHING_BEHIND_A_CLOSE_OF_A_SHARE = Scenario(
    held={A: 2, B: 1},
    bookings=(
        market_entry(B, SELL, 1, label=B_ENTRY),
        replace(closes_position(A, HALF), after=(B_ENTRY,)),
        resting_exit(A, LONG, 1, after=()),
    ),
    end=EndState(shares={}, venue=0),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, MARKET), (SELL, 1, REDUCE_ONLY, LIMIT)),
        B: ((SELL, 1, PLAIN, MARKET),),
    },
    precedences=((B, A),),
    later_prices=(TAKE_PROFIT_PRICE,),
)
EXITS_AND_A_CLOSE_OF_A_SHARE_BESIDE_AN_ENTRY_WEIGHED_BY_ITS_WORST_ANSWER = Scenario(
    held={D: 1, B: -1, C: 1, A: -2},
    bookings=(
        exits(D, 1, reduce_only=REDUCE_ONLY, after=()),
        market_entry(A, BUY, 2),
        waiting_on_nothing(closes_position(B, HALF)),
        exits(A, 1, reduce_only=REDUCE_ONLY, after=()),
    ),
    end=EndState(shares={A: 0.5, B: -0.5, C: 1, D: 1}, venue=2),
    sends={
        A: ((BUY, 0.5, REDUCE_ONLY, MARKET), (BUY, 2, PLAIN, MARKET)),
        B: ((BUY, 0.5, REDUCE_ONLY, MARKET),),
    },
)
CLOSE_OF_A_SHARE_WHOSE_FILL_READS_NOTHING = Scenario(
    held={E: 2},
    bookings=(closes_position(E, HALF),),
    venue=VenueOptions(answers={E: Answer.READS_NO_FILL}),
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
SCENARIOS = [
    pytest.param(
        EXIT_BEHIND_A_CLOSE_OF_A_SHARE,
        id="an exit booked behind a close of a share, behind an entry against the net",
    ),
    pytest.param(
        EXIT_OF_WHAT_A_CLOSE_OF_A_SHARE_LEFT,
        id="an exit booked behind a close of a share sends what the close left",
    ),
    pytest.param(
        EXIT_BEHIND_ITS_CANCEL_BEHIND_AN_ENTRY_AGAINST_THE_NET,
        id="an exit behind its profile's cancel, behind an entry against the net",
    ),
    pytest.param(
        EXIT_BEHIND_A_CLOSE_THAT_FINDS_THE_POSITION_GONE,
        id="an exit behind a close that finds the position gone opens none",
    ),
    pytest.param(
        TAKE_PROFIT_AHEAD_OF_A_CLOSE_OF_THE_WHOLE_POSITION,
        id="a take-profit booked ahead of a close of the whole position rests nothing",
    ),
    pytest.param(
        EXITS_AND_A_CLOSE_OF_A_SHARE_BESIDE_AN_ENTRY_WEIGHED_BY_ITS_WORST_ANSWER,
        id="exits and a close of a share beside an entry, weighed by its worst answer",
    ),
    pytest.param(
        TAKE_PROFIT_BOOKED_AFTER_NOTHING_BEHIND_A_CLOSE_OF_A_SHARE,
        id="a take-profit booked to wait on nothing, behind a close of a share",
    ),
]


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", SCENARIOS)
async def test_the_venue_receives_what_lets_every_profile_end_as_booked(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert_scenario_delivered(scenario, outcome)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", SCENARIOS)
async def test_the_invariants_of_one_run_hold(scenario, run, outcomes):
    outcome = await outcomes.of(scenario, run)

    assert_invariants_of_one_run(scenario, outcome)


@pytest.mark.parametrize("judging", list(Judging))
@pytest.mark.parametrize("scenario", SCENARIOS)
async def test_the_backtest_and_the_live_cycle_deliver_the_same(
    scenario, judging, outcomes
):
    backtest = await outcomes.of(scenario, run_in_backtest)
    live = await outcomes.of(scenario, LIVE_CYCLES[judging])

    assert_parity(scenario, backtest, live)


@pytest.mark.parametrize("run", RUNNERS)
async def test_every_booking_order_of_an_exit_behind_its_cancel_ends_alike(run):
    await assert_listing_independent(
        EXIT_BEHIND_ITS_CANCEL_BEHIND_AN_ENTRY_AGAINST_THE_NET, run
    )


@pytest.mark.parametrize("run", RUNNERS)
async def test_a_close_beside_an_exit_sized_after_it_reads_each_fill_once(run):
    outcome = await run(EXIT_OF_WHAT_A_CLOSE_OF_A_SHARE_LEFT)

    assert sorted(outcome.fill_reads.values()) == [1, 1]


@pytest.mark.parametrize("run", RUNNERS)
async def test_a_close_with_no_exit_sized_after_it_reads_its_fill_once(run):
    outcome = await run(CLOSE_OF_A_SHARE_WHOSE_FILL_READS_NOTHING)

    assert sorted(outcome.fill_reads.values()) == [1]
