import logging
import re
from functools import partial

import pytest
from venue_double_helpers import (
    BUY,
    ETH,
    SELL,
    Answer,
    Judging,
    OrderKind,
    VenueOptions,
)
from venue_invariant_helpers import (
    assert_end_state,
    assert_invariants_of_one_run,
    assert_listing_independent,
    assert_parity,
    assert_scenario_delivered,
    assert_sends,
)
from venue_scenario_helpers import (
    PLAIN,
    REDUCE_ONLY,
    SHORT_TAKE_PROFIT_PRICE,
    STEPS_PER_UNIT,
    TAKE_PROFIT_PRICE,
    UNIT,
    A,
    B,
    Batch,
    C,
    D,
    EndState,
    Outcome,
    RestingOrder,
    Scenario,
    exits,
    market_entry,
    replaces_resting_exit,
    resting_exit,
    run_in_backtest,
    run_in_live_cycles,
)

from robottraderslab.strategies import PositionSide
from robottraderslab_core.engine import StepCount

MARKET = OrderKind.MARKET
LIMIT = OrderKind.LIMIT
TRIGGER = OrderKind.TRIGGER
LONG = PositionSide.LONG
SHORT = PositionSide.SHORT
STOP_PRICE = 95.0
BELOW_THE_STOP = 90.0
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")
FLAT_AFTER_THE_TAKE_PROFIT = EndState(shares={}, venue=0)
CUT = "is cut by"

TAKE_PROFIT_IN_A_BATCH_FROM_FLAT = Scenario(
    held={},
    bookings=(Batch(orders=(market_entry(B, BUY, 2), resting_exit(B, LONG, 2))),),
    end=FLAT_AFTER_THE_TAKE_PROFIT,
    sends={B: ((BUY, 2, PLAIN, MARKET), (SELL, 2, REDUCE_ONLY, LIMIT))},
    later_prices=(TAKE_PROFIT_PRICE,),
)
TAKE_PROFIT_BOOKED_PLAIN_IN_A_BATCH_FROM_FLAT = Scenario(
    held={},
    bookings=(
        Batch(
            orders=(
                market_entry(B, BUY, 2),
                resting_exit(B, LONG, 2, reduce_only=PLAIN),
            )
        ),
    ),
    end=FLAT_AFTER_THE_TAKE_PROFIT,
    sends={B: ((BUY, 2, PLAIN, MARKET), (SELL, 2, REDUCE_ONLY, LIMIT))},
    later_prices=(TAKE_PROFIT_PRICE,),
)
TAKE_PROFIT_BOOKED_AFTER_ITS_ENTRY = Scenario(
    held={},
    bookings=(market_entry(B, BUY, 2), resting_exit(B, LONG, 2, reduce_only=PLAIN)),
    end=FLAT_AFTER_THE_TAKE_PROFIT,
    sends={B: ((BUY, 2, PLAIN, MARKET), (SELL, 2, REDUCE_ONLY, LIMIT))},
    later_prices=(TAKE_PROFIT_PRICE,),
)
TAKE_PROFIT_BOOKED_AFTER_NOTHING = Scenario(
    held={},
    bookings=(
        market_entry(B, BUY, 2),
        resting_exit(B, LONG, 2, reduce_only=PLAIN, after=()),
    ),
    end=FLAT_AFTER_THE_TAKE_PROFIT,
    sends={B: ((BUY, 2, PLAIN, MARKET), (SELL, 2, REDUCE_ONLY, LIMIT))},
    later_prices=(TAKE_PROFIT_PRICE,),
)
STOP_IN_A_BATCH_FROM_FLAT = Scenario(
    held={},
    bookings=(
        Batch(
            orders=(
                market_entry(B, BUY, 2),
                resting_exit(B, LONG, 2, kind=TRIGGER, price=STOP_PRICE),
            )
        ),
    ),
    end=FLAT_AFTER_THE_TAKE_PROFIT,
    sends={B: ((BUY, 2, PLAIN, MARKET), (SELL, 2, REDUCE_ONLY, TRIGGER))},
    later_prices=(BELOW_THE_STOP,),
)
STOP_BOOKED_PLAIN_IN_A_BATCH_FROM_FLAT = Scenario(
    held={},
    bookings=(
        Batch(
            orders=(
                market_entry(B, BUY, 2),
                resting_exit(
                    B, LONG, 2, kind=TRIGGER, price=STOP_PRICE, reduce_only=PLAIN
                ),
            )
        ),
    ),
    end=FLAT_AFTER_THE_TAKE_PROFIT,
    sends={B: ((BUY, 2, PLAIN, MARKET), (SELL, 2, REDUCE_ONLY, TRIGGER))},
    later_prices=(BELOW_THE_STOP,),
)
TAKE_PROFIT_BESIDE_AN_ENTRY_REFUSED_FOR_MARGIN = Scenario(
    held={},
    bookings=(Batch(orders=(market_entry(B, BUY, 2), resting_exit(B, LONG, 2))),),
    end=EndState(shares={}, venue=0),
    sends={B: ((BUY, 2, PLAIN, MARKET),)},
    venue=VenueOptions(answers={B: Answer.REFUSED}),
)
TAKE_PROFIT_BOOKED_PLAIN_BESIDE_AN_ENTRY_REFUSED_FOR_MARGIN = Scenario(
    held={},
    bookings=(
        Batch(
            orders=(
                market_entry(B, BUY, 2),
                resting_exit(B, LONG, 2, reduce_only=PLAIN),
            )
        ),
    ),
    end=EndState(
        shares={}, venue=0, resting=(RestingOrder(B, SELL, 2, reduce_only=PLAIN),)
    ),
    sends={B: ((BUY, 2, PLAIN, MARKET), (SELL, 2, PLAIN, LIMIT))},
    venue=VenueOptions(answers={B: Answer.REFUSED}),
)
EXIT_ABOVE_THE_POSITION_AN_ENTRY_GROWS = Scenario(
    held={A: 1},
    bookings=(market_entry(B, BUY, 2), resting_exit(A, LONG, 3)),
    end=EndState(shares={A: 1, B: 2}, venue=3, resting=(RestingOrder(A, SELL, 3),)),
    sends={A: ((SELL, 3, REDUCE_ONLY, LIMIT),), B: ((BUY, 2, PLAIN, MARKET),)},
)
EXIT_BEHIND_AN_ENTRY_AGAINST_THE_POSITION = Scenario(
    held={A: 3},
    bookings=(market_entry(B, SELL, 2), resting_exit(A, LONG, 3)),
    end=EndState(shares={A: 3, B: -2}, venue=1, resting=(RestingOrder(A, SELL, 1),)),
    sends={A: ((SELL, 1, REDUCE_ONLY, LIMIT),), B: ((SELL, 2, PLAIN, MARKET),)},
)
TWO_PROFILES_EACH_WITH_ITS_TAKE_PROFIT = Scenario(
    held={},
    bookings=(
        Batch(orders=(market_entry(A, BUY, 1), resting_exit(A, LONG, 1))),
        Batch(orders=(market_entry(C, BUY, 1), resting_exit(C, LONG, 1))),
    ),
    end=FLAT_AFTER_THE_TAKE_PROFIT,
    sends={
        A: ((BUY, 1, PLAIN, MARKET), (SELL, 1, REDUCE_ONLY, LIMIT)),
        C: ((BUY, 1, PLAIN, MARKET), (SELL, 1, REDUCE_ONLY, LIMIT)),
    },
    later_prices=(TAKE_PROFIT_PRICE,),
)
ONE_PROFILE_WITH_TWO_TAKE_PROFITS = Scenario(
    held={},
    bookings=(
        market_entry(A, BUY, 1),
        resting_exit(A, LONG, 1),
        market_entry(A, BUY, 1),
        resting_exit(A, LONG, 1),
    ),
    end=FLAT_AFTER_THE_TAKE_PROFIT,
    sends={
        A: (
            (BUY, 1, PLAIN, MARKET),
            (SELL, 1, REDUCE_ONLY, LIMIT),
            (BUY, 1, PLAIN, MARKET),
            (SELL, 1, REDUCE_ONLY, LIMIT),
        )
    },
    later_prices=(TAKE_PROFIT_PRICE,),
)
TAKE_PROFIT_THE_ENTRY_LEAVES_ALONE_IN_A_BATCH = Scenario(
    held={A: 2},
    bookings=(Batch(orders=(market_entry(B, BUY, 1), resting_exit(B, LONG, 1))),),
    end=EndState(shares={A: 2, B: 1}, venue=3, resting=(RestingOrder(B, SELL, 1),)),
    sends={B: ((BUY, 1, PLAIN, MARKET), (SELL, 1, REDUCE_ONLY, LIMIT))},
)
TAKE_PROFIT_THE_ENTRY_LEAVES_ALONE_AFTER_NOTHING = Scenario(
    held={A: 2},
    bookings=(market_entry(B, BUY, 1), resting_exit(B, LONG, 1, after=())),
    end=EndState(shares={A: 2, B: 1}, venue=3, resting=(RestingOrder(B, SELL, 1),)),
    sends={B: ((BUY, 1, PLAIN, MARKET), (SELL, 1, REDUCE_ONLY, LIMIT))},
)
TAKE_PROFIT_OF_ANOTHER_PROFILE_IN_THE_ENTRYS_BATCH = Scenario(
    held={A: 2},
    bookings=(Batch(orders=(market_entry(B, BUY, 1), resting_exit(A, LONG, 1))),),
    end=EndState(shares={A: 2, B: 1}, venue=3, resting=(RestingOrder(A, SELL, 1),)),
    sends={A: ((SELL, 1, REDUCE_ONLY, LIMIT),), B: ((BUY, 1, PLAIN, MARKET),)},
)
TWO_TAKE_PROFITS_OF_ONE_SIDE_BESIDE_AN_ENTRY_GIVING_THE_SECOND_ROOM = Scenario(
    held={A: 1, C: 1, B: -1},
    bookings=(
        resting_exit(C, LONG, 1),
        resting_exit(A, LONG, 1),
        market_entry(D, BUY, 1, after=()),
    ),
    end=EndState(shares={B: -1, D: 1}, venue=0),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, LIMIT),),
        C: ((SELL, 1, REDUCE_ONLY, LIMIT),),
        D: ((BUY, 1, PLAIN, MARKET),),
    },
    precedences=((A, D), (D, C)),
    later_prices=(TAKE_PROFIT_PRICE,),
)
TWO_TAKE_PROFITS_IN_ONE_BATCH_BESIDE_AN_ENTRY_GIVING_THE_SECOND_ROOM = Scenario(
    held={A: 1, C: 1, B: -1},
    bookings=(
        Batch(orders=(resting_exit(C, LONG, 1), resting_exit(A, LONG, 1))),
        market_entry(D, BUY, 1, after=()),
    ),
    end=EndState(shares={B: -1, D: 1}, venue=0),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, LIMIT),),
        C: ((SELL, 1, REDUCE_ONLY, LIMIT),),
        D: ((BUY, 1, PLAIN, MARKET),),
    },
    precedences=((D, A), (D, C)),
    later_prices=(TAKE_PROFIT_PRICE,),
)
TRIGGER_AND_LIMIT_OF_TWO_PROFILES_BESIDE_AN_ENTRY_GIVING_ROOM = Scenario(
    held={A: -1, B: -1, C: 1},
    bookings=(
        resting_exit(A, SHORT, 1, kind=TRIGGER),
        resting_exit(B, SHORT, 1),
        market_entry(D, SELL, 2, after=()),
        exits(C, 1, reduce_only=REDUCE_ONLY),
    ),
    end=EndState(shares={C: 1, D: -2}, venue=-1),
    sends={
        A: ((BUY, 1, REDUCE_ONLY, TRIGGER),),
        B: ((BUY, 1, REDUCE_ONLY, LIMIT),),
        D: ((SELL, 2, PLAIN, MARKET),),
    },
    precedences=((A, D), (D, B)),
    later_prices=(SHORT_TAKE_PROFIT_PRICE,),
)
TRIGGER_BOOKED_PLAIN_BEHIND_ITS_PROFILES_ENTRY_BESIDE_ANOTHERS_TAKE_PROFIT = Scenario(
    held={A: 2, C: 1},
    bookings=(
        market_entry(C, SELL, 1),
        resting_exit(A, LONG, 2, reduce_only=PLAIN),
        resting_exit(C, LONG, 1, reduce_only=PLAIN, kind=TRIGGER),
    ),
    end=EndState(shares={}, venue=0),
    sends={
        A: ((SELL, 2, REDUCE_ONLY, LIMIT),),
        C: ((SELL, 1, PLAIN, MARKET), (SELL, 1, REDUCE_ONLY, TRIGGER)),
    },
    later_prices=(TAKE_PROFIT_PRICE,),
)
TAKE_PROFIT_BOOKED_AFTER_NOTHING_BEHIND_ITS_PROFILES_ENTRY = Scenario(
    held={C: 1, A: -3},
    bookings=(
        exits(C, 1, after=()),
        market_entry(A, BUY, 2),
        resting_exit(A, SHORT, 1, after=()),
    ),
    end=EndState(shares={}, venue=0),
    sends={
        A: ((BUY, 1, REDUCE_ONLY, LIMIT), (BUY, 2, PLAIN, MARKET)),
        C: ((SELL, 1, PLAIN, MARKET),),
    },
    later_prices=(SHORT_TAKE_PROFIT_PRICE,),
)
TAKE_PROFIT_RIDING_WITH_AN_EXIT_THAT_HAS_NO_ROOM = Scenario(
    held={B: 2, D: -1, A: 1},
    bookings=(
        Batch(orders=(exits(D, 1, reduce_only=REDUCE_ONLY), resting_exit(A, LONG, 1))),
        resting_exit(B, LONG, 2),
    ),
    end=EndState(shares={B: 1, D: -1}, venue=0),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, LIMIT),),
        B: ((SELL, 1, REDUCE_ONLY, LIMIT),),
    },
    precedences=((A, B),),
    later_prices=(TAKE_PROFIT_PRICE,),
)
TAKE_PROFIT_BEYOND_THE_POSITION_BESIDE_ITS_PROFILES_ENTRY_ON_ANOTHER_SYMBOL = Scenario(
    held={A: 1},
    bookings=(market_entry(A, BUY, 1, symbol=ETH), resting_exit(A, LONG, 3)),
    end=EndState(shares={}, venue=0),
    sends={A: ((SELL, 1, REDUCE_ONLY, LIMIT), (BUY, 1, PLAIN, MARKET))},
    later_prices=(TAKE_PROFIT_PRICE,),
)
ENTRIES_ON_BOTH_SIDES = (
    market_entry(C, BUY, 1),
    market_entry(B, SELL, 1),
)
EXIT_BESIDE_ENTRIES_ON_BOTH_SIDES_THE_LONG_REFUSED = Scenario(
    held={A: 1},
    bookings=(*ENTRIES_ON_BOTH_SIDES, resting_exit(A, LONG, 1)),
    end=EndState(shares={A: 1, B: -1}, venue=0),
    sends={B: ((SELL, 1, PLAIN, MARKET),), C: ((BUY, 1, PLAIN, MARKET),)},
    venue=VenueOptions(answers={C: Answer.REFUSED}),
)
EXIT_BOOKED_PLAIN_BESIDE_ENTRIES_ON_BOTH_SIDES_THE_LONG_REFUSED = Scenario(
    held={A: 1},
    bookings=(*ENTRIES_ON_BOTH_SIDES, resting_exit(A, LONG, 1, reduce_only=PLAIN)),
    end=EndState(
        shares={A: 1, B: -1},
        venue=0,
        resting=(RestingOrder(A, SELL, 1, reduce_only=PLAIN),),
    ),
    sends={
        A: ((SELL, 1, PLAIN, LIMIT),),
        B: ((SELL, 1, PLAIN, MARKET),),
        C: ((BUY, 1, PLAIN, MARKET),),
    },
    venue=VenueOptions(answers={C: Answer.REFUSED}),
)
EXIT_BESIDE_ENTRIES_ON_BOTH_SIDES_BOTH_FILLED = Scenario(
    held={A: 1},
    bookings=(*ENTRIES_ON_BOTH_SIDES, resting_exit(A, LONG, 1)),
    end=EndState(
        shares={A: 1, B: -1, C: 1}, venue=1, resting=(RestingOrder(A, SELL, 1),)
    ),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, LIMIT),),
        B: ((SELL, 1, PLAIN, MARKET),),
        C: ((BUY, 1, PLAIN, MARKET),),
    },
)
EXIT_BOOKED_PLAIN_BESIDE_ENTRIES_ON_BOTH_SIDES_BOTH_FILLED = Scenario(
    held={A: 1},
    bookings=(*ENTRIES_ON_BOTH_SIDES, resting_exit(A, LONG, 1, reduce_only=PLAIN)),
    end=EndState(
        shares={A: 1, B: -1, C: 1}, venue=1, resting=(RestingOrder(A, SELL, 1),)
    ),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, LIMIT),),
        B: ((SELL, 1, PLAIN, MARKET),),
        C: ((BUY, 1, PLAIN, MARKET),),
    },
)
EXIT_MOVED_INTO_A_TRAILING_BATCH = Scenario(
    held={A: 1, B: -3, C: 2},
    bookings=(
        Batch(
            orders=(
                exits(A, 1),
                exits(B, 3),
                resting_exit(C, LONG, 3, reduce_only=PLAIN),
            )
        ),
    ),
    end=EndState(
        shares={A: 0, B: 0, C: 2},
        venue=2,
        resting=(RestingOrder(C, SELL, 2), RestingOrder(C, SELL, 1, reduce_only=PLAIN)),
    ),
    sends={
        A: ((SELL, 1, PLAIN, MARKET),),
        B: ((BUY, 1, REDUCE_ONLY, MARKET), (BUY, 2, PLAIN, MARKET)),
        C: ((SELL, 2, REDUCE_ONLY, LIMIT), (SELL, 1, PLAIN, LIMIT)),
    },
)
REPLACEMENT_OF_A_TAKE_PROFIT_ABOVE_THE_POSITION = Scenario(
    held={A: 2},
    resting_exits={A: 1},
    bookings=(replaces_resting_exit(A, LONG, 3),),
    end=EndState(shares={A: 2}, venue=2, resting=(RestingOrder(A, SELL, 2),)),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, OrderKind.CANCEL), (SELL, 2, REDUCE_ONLY, LIMIT))
    },
)
EXIT_BESIDE_TAKE_PROFITS_COVERING_THE_POSITION = Scenario(
    held={A: 1, B: 1},
    resting_exits={A: 1, B: 1},
    bookings=(resting_exit(B, LONG, 1),),
    end=EndState(
        shares={A: 1, B: 1},
        venue=2,
        resting=(RestingOrder(A, SELL, 1), RestingOrder(B, SELL, 1)),
    ),
    sends={},
    venue=VenueOptions(locks_position=True),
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
TAKE_PROFITS_BOOKED_WITH_THEIR_ENTRY = [
    pytest.param(
        TAKE_PROFIT_IN_A_BATCH_FROM_FLAT,
        id="a batch from flat rests its take-profit, booked reduce-only",
    ),
    pytest.param(
        TAKE_PROFIT_BOOKED_PLAIN_IN_A_BATCH_FROM_FLAT,
        id="a batch from flat rests its take-profit, booked plain",
    ),
    pytest.param(
        TAKE_PROFIT_BOOKED_AFTER_ITS_ENTRY,
        id="two actions from flat rest the take-profit, the default waits",
    ),
    pytest.param(
        TAKE_PROFIT_BOOKED_AFTER_NOTHING,
        id="two actions from flat rest the take-profit, booked to wait on nothing",
    ),
    pytest.param(
        STOP_IN_A_BATCH_FROM_FLAT,
        id="a batch from flat rests its stop, booked reduce-only",
    ),
    pytest.param(
        STOP_BOOKED_PLAIN_IN_A_BATCH_FROM_FLAT,
        id="a batch from flat rests its stop, booked plain",
    ),
    pytest.param(
        EXIT_ABOVE_THE_POSITION_AN_ENTRY_GROWS,
        id="an exit above the position held rests once the entry growing it filled",
    ),
    pytest.param(
        TWO_PROFILES_EACH_WITH_ITS_TAKE_PROFIT,
        id="two profiles each booking a batch from flat",
    ),
    pytest.param(
        ONE_PROFILE_WITH_TWO_TAKE_PROFITS,
        id="one profile booking entry, take-profit, entry, take-profit from flat",
    ),
]
SCENARIOS_WITH_AN_END = [
    *TAKE_PROFITS_BOOKED_WITH_THEIR_ENTRY,
    pytest.param(
        TAKE_PROFIT_BESIDE_AN_ENTRY_REFUSED_FOR_MARGIN,
        id="a batch from flat whose entry is refused for margin, booked reduce-only",
    ),
    pytest.param(
        TAKE_PROFIT_BOOKED_PLAIN_BESIDE_AN_ENTRY_REFUSED_FOR_MARGIN,
        id="a batch from flat whose entry is refused for margin, booked plain",
    ),
    pytest.param(
        EXIT_BEHIND_AN_ENTRY_AGAINST_THE_POSITION,
        id="an exit behind another profile's entry against the position",
    ),
    pytest.param(
        TAKE_PROFIT_THE_ENTRY_LEAVES_ALONE_IN_A_BATCH,
        id="a take-profit the entry leaves alone, in one batch",
    ),
    pytest.param(
        TAKE_PROFIT_THE_ENTRY_LEAVES_ALONE_AFTER_NOTHING,
        id="a take-profit the entry leaves alone, booked to wait on nothing",
    ),
    pytest.param(
        EXIT_BESIDE_ENTRIES_ON_BOTH_SIDES_THE_LONG_REFUSED,
        id="entries on both sides, the long refused, booked reduce-only",
    ),
    pytest.param(
        EXIT_BOOKED_PLAIN_BESIDE_ENTRIES_ON_BOTH_SIDES_THE_LONG_REFUSED,
        id="entries on both sides, the long refused, booked plain",
    ),
    pytest.param(
        EXIT_BESIDE_ENTRIES_ON_BOTH_SIDES_BOTH_FILLED,
        id="entries on both sides, both filled, booked reduce-only",
    ),
    pytest.param(
        EXIT_BOOKED_PLAIN_BESIDE_ENTRIES_ON_BOTH_SIDES_BOTH_FILLED,
        id="entries on both sides, both filled, booked plain",
    ),
    pytest.param(
        REPLACEMENT_OF_A_TAKE_PROFIT_ABOVE_THE_POSITION,
        id="a modification replacing a take-profit with an exit above the position",
    ),
    pytest.param(
        TAKE_PROFIT_OF_ANOTHER_PROFILE_IN_THE_ENTRYS_BATCH,
        id="a take-profit of another profile, in the entry's batch",
    ),
    pytest.param(
        TWO_TAKE_PROFITS_OF_ONE_SIDE_BESIDE_AN_ENTRY_GIVING_THE_SECOND_ROOM,
        id="two take-profits of one side, the second resting once an entry gives room",
    ),
    pytest.param(
        TWO_TAKE_PROFITS_IN_ONE_BATCH_BESIDE_AN_ENTRY_GIVING_THE_SECOND_ROOM,
        id="two take-profits in one batch, resting once an entry gives room",
    ),
    pytest.param(
        TRIGGER_AND_LIMIT_OF_TWO_PROFILES_BESIDE_AN_ENTRY_GIVING_ROOM,
        id="a trigger and a limit of two profiles, the limit resting after an entry",
    ),
    pytest.param(
        TRIGGER_BOOKED_PLAIN_BEHIND_ITS_PROFILES_ENTRY_BESIDE_ANOTHERS_TAKE_PROFIT,
        id="a trigger booked plain, behind its profile's entry, beside a take-profit",
    ),
    pytest.param(
        TAKE_PROFIT_BOOKED_AFTER_NOTHING_BEHIND_ITS_PROFILES_ENTRY,
        id="a take-profit booked to wait on nothing, ahead of its profile's entry",
    ),
    pytest.param(
        TAKE_PROFIT_RIDING_WITH_AN_EXIT_THAT_HAS_NO_ROOM,
        id="a take-profit riding in a batch beside an exit that has no room",
    ),
    pytest.param(
        TAKE_PROFIT_BEYOND_THE_POSITION_BESIDE_ITS_PROFILES_ENTRY_ON_ANOTHER_SYMBOL,
        id="a take-profit beyond the position, beside its profile's entry on ETH",
    ),
]
EVERY_SCENARIO = [
    *SCENARIOS_WITH_AN_END,
    pytest.param(
        EXIT_BESIDE_TAKE_PROFITS_COVERING_THE_POSITION,
        id="a resting exit beside take-profits covering the position, locked",
    ),
    pytest.param(
        EXIT_MOVED_INTO_A_TRAILING_BATCH,
        id="a resting exit beyond the position in a batch of exits",
    ),
]
SCENARIOS_OF_SEVERAL_PROFILES = [
    pytest.param(
        EXIT_ABOVE_THE_POSITION_AN_ENTRY_GROWS,
        id="an exit above the position held beside the entry growing it",
    ),
    pytest.param(
        EXIT_BEHIND_AN_ENTRY_AGAINST_THE_POSITION,
        id="an exit behind another profile's entry against the position",
    ),
    pytest.param(
        TWO_PROFILES_EACH_WITH_ITS_TAKE_PROFIT,
        id="two profiles each booking a batch from flat",
    ),
    pytest.param(
        TAKE_PROFIT_THE_ENTRY_LEAVES_ALONE_AFTER_NOTHING,
        id="a take-profit the entry leaves alone, booked to wait on nothing",
    ),
    pytest.param(
        EXIT_BESIDE_ENTRIES_ON_BOTH_SIDES_THE_LONG_REFUSED,
        id="entries on both sides, the long refused, booked reduce-only",
    ),
    pytest.param(
        EXIT_BOOKED_PLAIN_BESIDE_ENTRIES_ON_BOTH_SIDES_THE_LONG_REFUSED,
        id="entries on both sides, the long refused, booked plain",
    ),
    pytest.param(
        EXIT_BOOKED_PLAIN_BESIDE_ENTRIES_ON_BOTH_SIDES_BOTH_FILLED,
        id="entries on both sides, both filled, booked plain",
    ),
    pytest.param(
        EXIT_BESIDE_ENTRIES_ON_BOTH_SIDES_BOTH_FILLED,
        id="entries on both sides, both filled, booked reduce-only",
    ),
    pytest.param(
        EXIT_MOVED_INTO_A_TRAILING_BATCH,
        id="a resting exit beyond the position in a batch of exits",
    ),
]


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", SCENARIOS_WITH_AN_END)
async def test_the_venue_receives_what_lets_every_profile_end_as_booked(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert_scenario_delivered(scenario, outcome)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", EVERY_SCENARIO)
async def test_the_invariants_of_one_run_hold(scenario, run, outcomes):
    outcome = await outcomes.of(scenario, run)

    assert_invariants_of_one_run(scenario, outcome)


@pytest.mark.parametrize("judging", list(Judging))
@pytest.mark.parametrize("scenario", EVERY_SCENARIO)
async def test_the_backtest_and_the_live_cycle_deliver_the_same(
    scenario, judging, outcomes
):
    backtest = await outcomes.of(scenario, run_in_backtest)
    live = await outcomes.of(scenario, LIVE_CYCLES[judging])

    assert_parity(scenario, backtest, live)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", SCENARIOS_OF_SEVERAL_PROFILES)
async def test_every_booking_order_ends_alike(scenario, run):
    await assert_listing_independent(scenario, run)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", TAKE_PROFITS_BOOKED_WITH_THEIR_ENTRY)
async def test_a_resting_exit_arrives_on_the_position_its_entry_opened(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert _positions_resting_orders_met(outcome) == _positions_entries_left(outcome)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", TAKE_PROFITS_BOOKED_WITH_THEIR_ENTRY)
async def test_no_exit_is_refused_or_cut(scenario, run, outcomes):
    outcome = await outcomes.of(scenario, run)

    assert _refused_or_cut(outcome.records) == []


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(
            TAKE_PROFIT_BESIDE_AN_ENTRY_REFUSED_FOR_MARGIN,
            id="a batch from flat whose entry is refused for margin, booked reduce-only",
        ),
        pytest.param(
            TAKE_PROFIT_BOOKED_PLAIN_BESIDE_AN_ENTRY_REFUSED_FOR_MARGIN,
            id="a batch from flat whose entry is refused for margin, booked plain",
        ),
        pytest.param(
            EXIT_BEHIND_AN_ENTRY_AGAINST_THE_POSITION,
            id="an exit behind another profile's entry against the position",
        ),
        pytest.param(
            EXIT_BESIDE_ENTRIES_ON_BOTH_SIDES_THE_LONG_REFUSED,
            id="entries on both sides, the long refused, booked reduce-only",
        ),
        pytest.param(
            EXIT_BOOKED_PLAIN_BESIDE_ENTRIES_ON_BOTH_SIDES_THE_LONG_REFUSED,
            id="entries on both sides, the long refused, booked plain",
        ),
        pytest.param(
            EXIT_BESIDE_ENTRIES_ON_BOTH_SIDES_BOTH_FILLED,
            id="entries on both sides, both filled, booked reduce-only",
        ),
        pytest.param(
            EXIT_BOOKED_PLAIN_BESIDE_ENTRIES_ON_BOTH_SIDES_BOTH_FILLED,
            id="entries on both sides, both filled, booked plain",
        ),
    ],
)
async def test_no_exit_is_refused(scenario, run, outcomes):
    outcome = await outcomes.of(scenario, run)

    assert _refused(outcome.records) == []


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(
            TAKE_PROFIT_THE_ENTRY_LEAVES_ALONE_IN_A_BATCH,
            id="a take-profit of the entry's profile",
        ),
        pytest.param(
            TAKE_PROFIT_OF_ANOTHER_PROFILE_IN_THE_ENTRYS_BATCH,
            id="a take-profit of another profile",
        ),
    ],
)
async def test_a_take_profit_the_entry_leaves_alone_goes_in_the_entrys_call(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert len({arrival.call for arrival in outcome.arrivals}) == 1


@pytest.mark.parametrize(
    "run",
    [
        pytest.param(
            LIVE_CYCLES[Judging.IN_ARRIVAL_ORDER],
            id="live cycles judged in arrival order",
        ),
        pytest.param(
            LIVE_CYCLES[Judging.IN_REVERSE], id="live cycles judged in reverse"
        ),
    ],
)
async def test_a_take_profit_the_entry_leaves_alone_goes_beside_the_entry(
    run, outcomes
):
    outcome = await outcomes.of(TAKE_PROFIT_THE_ENTRY_LEAVES_ALONE_AFTER_NOTHING, run)

    assert [arrival.held_steps for arrival in outcome.arrivals] == [
        2 * STEPS_PER_UNIT,
        2 * STEPS_PER_UNIT,
    ]


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(
    ("scenario", "tag", "cut_units"),
    [
        pytest.param(
            TAKE_PROFIT_BESIDE_AN_ENTRY_REFUSED_FOR_MARGIN,
            B,
            2,
            id="a take-profit beside an entry refused for margin",
        ),
        pytest.param(
            EXIT_BEHIND_AN_ENTRY_AGAINST_THE_POSITION,
            A,
            2,
            id="an exit behind another profile's entry against the position",
        ),
        pytest.param(
            EXIT_BESIDE_ENTRIES_ON_BOTH_SIDES_THE_LONG_REFUSED,
            A,
            1,
            id="an exit beside entries on both sides, the long refused",
        ),
        pytest.param(
            REPLACEMENT_OF_A_TAKE_PROFIT_ABOVE_THE_POSITION,
            A,
            1,
            id="a modification replacing a take-profit above the position",
        ),
    ],
)
async def test_a_resting_exit_cut_to_what_the_position_leaves(
    scenario, tag, cut_units, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert _levels_naming(outcome.records, tag, cut_units) == ["WARNING"]


@pytest.mark.parametrize("run", RUNNERS)
async def test_a_plain_part_beyond_the_position_rests_beside_the_reduce_only_part(
    run, outcomes
):
    outcome = await outcomes.of(EXIT_MOVED_INTO_A_TRAILING_BATCH, run)

    assert_sends(EXIT_MOVED_INTO_A_TRAILING_BATCH, outcome)
    assert_end_state(EXIT_MOVED_INTO_A_TRAILING_BATCH, outcome)
    assert len(_bookings_of(outcome, C)) == 1


@pytest.mark.parametrize("run", RUNNERS)
async def test_a_resting_exit_beside_take_profits_covering_the_position(run, outcomes):
    outcome = await outcomes.of(EXIT_BESIDE_TAKE_PROFITS_COVERING_THE_POSITION, run)

    assert outcome.released == ()
    assert_sends(EXIT_BESIDE_TAKE_PROFITS_COVERING_THE_POSITION, outcome)
    assert _levels_naming(outcome.records, B, 1) == ["WARNING"]
    assert_end_state(EXIT_BESIDE_TAKE_PROFITS_COVERING_THE_POSITION, outcome)


def _refused_or_cut(records: tuple[logging.LogRecord, ...]) -> list[str]:
    return [
        record.getMessage()
        for record in records
        if record.levelno >= logging.ERROR or CUT in record.getMessage()
    ]


def _refused(records: tuple[logging.LogRecord, ...]) -> list[str]:
    return [
        record.getMessage() for record in records if record.levelno >= logging.ERROR
    ]


def _levels_naming(
    records: tuple[logging.LogRecord, ...], tag: str, units: int
) -> list[str]:
    return [
        record.levelname
        for record in records
        if tag in record.getMessage() and _states_units(record.getMessage(), units)
    ]


def _states_units(message: str, units: int) -> bool:
    return units * UNIT in {float(number) for number in NUMBER.findall(message)}


def _bookings_of(outcome: Outcome, tag: str) -> set[str | None]:
    return {arrival.booking for arrival in outcome.arrivals if arrival.tag == tag}


def _positions_resting_orders_met(outcome: Outcome) -> list[StepCount]:
    return [
        arrival.held_steps for arrival in outcome.arrivals if arrival.kind is not MARKET
    ]


def _positions_entries_left(outcome: Outcome) -> list[StepCount]:
    return [
        arrival.held_steps + arrival.steps
        for arrival in outcome.arrivals
        if arrival.kind is MARKET
    ]
