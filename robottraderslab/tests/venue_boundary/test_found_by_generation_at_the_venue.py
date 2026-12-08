import logging
from dataclasses import replace
from functools import partial

import pytest
from _pytest.mark import ParameterSet
from venue_double_helpers import (
    BUY,
    ETH,
    SELL,
    Answer,
    FillsPart,
    Judging,
    OrderKind,
    VenueOptions,
)
from venue_invariant_helpers import (
    assert_conserved,
    assert_listing_ends_alike,
    assert_listing_independent,
    assert_no_position_refusal,
    assert_nothing_plain_could_reduce,
    assert_parity,
    assert_scenario_delivered,
)
from venue_scenario_helpers import (
    PLAIN,
    REDUCE_ONLY,
    A,
    B,
    Batch,
    C,
    D,
    E,
    EndState,
    Outcome,
    Scenario,
    calls_of,
    closes,
    exits,
    market_entry,
    run_in_backtest,
    run_in_live_cycles,
)

from robottraderslab.backtester.simulator.order_models import (
    new_execution_id_and_sequence,
)

C_ENTRY = "c entry"
B_ENTRY = "b entry"
B_CLOSE = "b close"
A_ENTRY = "a entry"
C_EXIT = "c exit"
D_EXIT = "d exit"
E_AND_A_CLOSES = "e and a closes"
E_ENTRY = "e entry"
C_CLOSE = "c close"
B_EXIT = "b exit"
A_AND_E_EXITS = "a and e exits"
OPENING_FILLS = 1
MARKET = OrderKind.MARKET

PLAIN_EXIT_BESIDE_A_REDUCE_ONLY_EXIT = Scenario(
    held={A: 1, B: 1, C: -1},
    bookings=(exits(A, 1), exits(B, 1, after=())),
)
REDUCE_ONLY_EXIT_BESIDE_THE_PLAIN_EXIT_IT_COUNTS_ON = Scenario(
    held={A: 1, B: -1},
    bookings=(exits(A, 1), exits(B, 1, after=())),
)
REDUCE_ONLY_EXIT_BOOKED_AHEAD_OF_THE_PLAIN_EXIT_IT_COUNTS_ON = Scenario(
    held={A: 1, C: -1},
    bookings=(exits(C, 1, reduce_only=REDUCE_ONLY), exits(A, 1)),
)
ENTRY_AGAINST_THE_NET_BESIDE_AN_EARLIER_EXIT = Scenario(
    held={B: 1},
    bookings=(closes(B), market_entry(A, SELL, 1, after=())),
)
ENTRY_WITH_THE_NET_BESIDE_AN_EARLIER_PLAIN_PART = Scenario(
    held={A: -1, B: 2},
    bookings=(closes(B), market_entry(C, BUY, 1, after=())),
)
EXIT_SIZED_ON_AN_ENTRY_FILLED_SHORT = Scenario(
    held={A: -1, B: 2},
    bookings=(market_entry(C, BUY, 1), closes(B)),
    venue=VenueOptions(answers={C: Answer.REFUSED}),
)
EXITS_SHARING_THE_POSITION_WITHOUT_FREE_MARGIN = Scenario(
    held={A: 1, B: -1, C: -1},
    bookings=(Batch(orders=(exits(C, 1), exits(B, 1))),),
    venue=VenueOptions(no_free_margin=True),
)
ENTRY_BESIDE_AN_EXIT_OF_A_POSITION_TAKEN_OFF = Scenario(
    held={B: 1},
    bookings=(closes(B), market_entry(A, BUY, 1, after=())),
    venue=VenueOptions(position_gone_before_first_order=True),
)
EXIT_BEHIND_ONE_OF_TWO_ENTRIES_TAKING_ITS_POSITION = Scenario(
    held={A: -1, B: -1},
    bookings=(
        market_entry(C, BUY, 1),
        market_entry(C, BUY, 1, label=C_ENTRY),
        exits(A, 1, after=(C_ENTRY,)),
    ),
)
PLAIN_EXIT_BEHIND_A_PART_REFUSED_ONCE_THE_POSITION_IS_GONE = Scenario(
    held={A: -1, B: -1, C: 1},
    bookings=(closes(A), exits(B, 1)),
    venue=VenueOptions(position_gone_before_first_order=True),
)
REDUCE_ONLY_EXIT_SHARING_ITS_SIDE_WITH_A_PLAIN_EXIT = Scenario(
    held={A: 1, B: 1, C: -1},
    bookings=(exits(B, 1, reduce_only=REDUCE_ONLY), exits(A, 1)),
)
OPPOSITE_EXITS_OF_A_POSITION_TAKEN_OFF = Scenario(
    held={A: 1, B: -2},
    bookings=(Batch(orders=(closes(A), closes(B))),),
    venue=VenueOptions(position_gone_before_first_order=True),
)
EXIT_IN_A_BATCH_BEHIND_AN_ENTRY_AGAINST_IT = Scenario(
    held={B: 1},
    bookings=(
        market_entry(A, SELL, 1),
        Batch(orders=(exits(B, 1, reduce_only=REDUCE_ONLY), market_entry(A, SELL, 1))),
    ),
)
EXIT_BEHIND_AN_ENTRY_GROWING_A_POSITION_TAKEN_OFF = Scenario(
    held={A: 1},
    bookings=(market_entry(B, BUY, 1), exits(A, 1)),
    venue=VenueOptions(position_gone_before_first_order=True),
)
EXIT_MOVED_AHEAD_OF_THE_BATCH_HOLDING_ITS_PLAIN_PART = Scenario(
    held={A: -1, B: 1},
    bookings=(Batch(orders=(market_entry(C, BUY, 1), closes(B))), closes(A)),
)
REDUCE_ONLY_EXIT_BESIDE_AN_ENTRY_GROWING_ITS_SIDE = Scenario(
    held={A: -1, B: 1},
    bookings=(exits(A, 1, reduce_only=REDUCE_ONLY), market_entry(C, SELL, 1)),
)
EXIT_IN_FLIGHT_BESIDE_AN_ENTRY_GROWING_ITS_SIDE = Scenario(
    held={B: 1, C: -1},
    bookings=(market_entry(A, BUY, 1), closes(B, after=())),
)
REDUCE_ONLY_EXITS_SHARING_A_POSITION_SHORT_OF_BOTH = Scenario(
    held={A: -1, B: 1, C: 1},
    bookings=(
        Batch(
            orders=(
                exits(B, 1, reduce_only=REDUCE_ONLY),
                exits(C, 1, reduce_only=REDUCE_ONLY),
            )
        ),
    ),
)
EXIT_APART_FROM_A_BATCH_OF_TWO_ENTRIES = Scenario(
    held={C: -3, B: 2, A: 1},
    bookings=(
        market_entry(B, BUY, 2, label=B_ENTRY),
        closes(C),
        Batch(orders=(market_entry(B, SELL, 2), market_entry(A, BUY, 2))),
    ),
    venue=VenueOptions(answers={A: Answer.FILLS, B: Answer.FILLS}),
)
EXIT_AFTER_NOTHING_BESIDE_AN_EXIT_BEHIND_ANOTHER = Scenario(
    held={A: 2, B: 1},
    bookings=(exits(B, 1), exits(A, 1), exits(A, 1, after=())),
)
ENTRY_AFTER_A_CLOSE_MOVED_AHEAD_OF_AN_ENTRY_RESENT = Scenario(
    held={B: 1},
    bookings=(
        market_entry(A, SELL, 1),
        closes(B, label=B_CLOSE),
        market_entry(A, BUY, 1, after=(B_CLOSE,)),
        market_entry(A, BUY, 1),
    ),
    venue=VenueOptions(answers={A: Answer.GIVES_UP}),
)
TWIN_PLAIN_EXITS_ONE_AWAITED_BY_AN_ENTRY_OF_UNREAD_FILL = Scenario(
    held={C: -2, D: 2, E: -1},
    bookings=(
        market_entry(B, BUY, 1, label=B_ENTRY),
        exits(D, 1, after=(B_ENTRY,), label=D_EXIT),
        market_entry(A, BUY, 1, after=(D_EXIT,), label=A_ENTRY),
        exits(D, 1),
        closes(E, after=(A_ENTRY,)),
    ),
    venue=VenueOptions(answers={A: Answer.READS_NO_FILL, B: Answer.FILLS}),
    end=EndState(shares={A: 1, B: 1, C: -2}, venue=0),
    sends={
        A: ((BUY, 1, PLAIN, MARKET),),
        B: ((BUY, 1, PLAIN, MARKET),),
        D: ((SELL, 1, PLAIN, MARKET), (SELL, 1, PLAIN, MARKET)),
        E: ((BUY, 1, REDUCE_ONLY, MARKET),),
    },
)
EXIT_OF_A_BATCH_BESIDE_AN_EARLIER_TAG_WAITING_ON_ITS_OWN_EXIT = Scenario(
    held={A: 1, B: 1, C: 3, D: -1, E: 2},
    bookings=(
        Batch(orders=(exits(A, 1, reduce_only=REDUCE_ONLY), closes(B), exits(E, 1))),
        Batch(orders=(exits(C, 1, reduce_only=REDUCE_ONLY), exits(D, 1), exits(E, 1))),
        exits(C, 1, reduce_only=REDUCE_ONLY, label=C_EXIT),
        exits(C, 1, after=(C_EXIT,)),
    ),
    venue=VenueOptions(no_free_margin=True),
)
CLOSE_BESIDE_AN_EARLIER_TAG_WAITING_ON_IT = Scenario(
    held={A: 2, B: -1, D: 2, E: -2},
    bookings=(
        Batch(orders=(closes(E), closes(A)), label=E_AND_A_CLOSES),
        Batch(orders=(closes(D), exits(B, 1)), after=(E_AND_A_CLOSES,)),
    ),
    end=EndState(shares={}, venue=0),
)
EXIT_KEEPING_ROOM_FOR_EXITS_WAITING_ON_ONE_WITH_NONE = Scenario(
    held={A: 2, B: -2, C: 3, D: -3, E: 1},
    bookings=(
        exits(D, 3, reduce_only=REDUCE_ONLY, label=D_EXIT),
        exits(B, 1),
        Batch(
            orders=(
                exits(E, 1, reduce_only=REDUCE_ONLY),
                exits(C, 3, reduce_only=REDUCE_ONLY),
            ),
            after=(D_EXIT,),
        ),
        exits(A, 1),
    ),
    end=EndState(shares={A: 1, B: -1, C: 1, D: -3, E: 1}, venue=-1),
)
ENTRY_TAKING_A_CAPPED_EXITS_ROOM_BESIDE_ONE_GIVING_IT = Scenario(
    held={A: 3, B: -1, C: -1, D: -3, E: 2},
    bookings=(
        market_entry(E, SELL, 2, label=E_ENTRY),
        closes(C, label=C_CLOSE),
        exits(A, 2, after=(C_CLOSE,)),
        Batch(
            orders=(exits(B, 1, reduce_only=REDUCE_ONLY), market_entry(D, BUY, 2)),
            after=(),
        ),
        market_entry(E, BUY, 3, after=()),
    ),
    venue=VenueOptions(answers={D: Answer.FILLS, E: Answer.FILLS}),
    end=EndState(shares={A: 1, D: -1, E: 3}, venue=3),
)
ENTRY_TAKING_A_CAPPED_EXITS_ROOM_BESIDE_AN_AWAITED_ONE = Scenario(
    held={A: 1, B: -1, C: -2, D: -2},
    bookings=(
        market_entry(E, BUY, 1, label=E_ENTRY),
        exits(D, 2, reduce_only=REDUCE_ONLY),
        closes(C, after=(E_ENTRY,)),
        Batch(
            orders=(
                exits(B, 1),
                exits(A, 1, reduce_only=REDUCE_ONLY),
                market_entry(E, SELL, 3),
            ),
            after=(),
        ),
    ),
    venue=VenueOptions(answers={E: Answer.FILLS}),
    end=EndState(shares={E: -2}, venue=-2),
)
CAPPED_EXIT_BESIDE_ENTRIES_REFUSED_OR_FILLED_IN_PART = Scenario(
    held={C: 1, E: -2},
    bookings=(
        Batch(
            orders=(
                exits(C, 1, reduce_only=REDUCE_ONLY),
                market_entry(B, SELL, 3),
                closes(E),
            ),
            after=(),
        ),
        market_entry(D, SELL, 1),
        market_entry(D, BUY, 3, after=()),
        market_entry(D, BUY, 1),
    ),
    venue=VenueOptions(answers={B: FillsPart(quantity=0.5), D: Answer.REFUSED}),
    end=EndState(shares={B: -0.5}, venue=-0.5),
)
TWIN_EXITS_ONE_AWAITED_BY_A_CAPPED_EXIT = Scenario(
    held={A: -1, B: 3},
    bookings=(
        market_entry(A, SELL, 1),
        exits(B, 1, label=B_EXIT),
        market_entry(A, BUY, 1),
        exits(B, 1),
        exits(B, 1, reduce_only=REDUCE_ONLY, after=(B_EXIT,)),
    ),
    venue=VenueOptions(answers={A: Answer.REFUSED}),
)
TWIN_EXITS_ONE_AWAITED_BY_A_CAPPED_EXIT_LISTED_AGAIN = replace(
    TWIN_EXITS_ONE_AWAITED_BY_A_CAPPED_EXIT,
    bookings=(
        market_entry(A, SELL, 1),
        market_entry(A, BUY, 1),
        exits(B, 1),
        exits(B, 1, label=B_EXIT),
        exits(B, 1, reduce_only=REDUCE_ONLY, after=(B_EXIT,)),
    ),
)
TWIN_CAPPED_EXITS_ONE_IN_A_BATCH_ANOTHER_WAITS_ON = Scenario(
    held={A: 1, B: 1, C: -2, D: 1, E: 2},
    bookings=(
        Batch(
            orders=(exits(A, 1), exits(E, 1, reduce_only=REDUCE_ONLY)),
            label=A_AND_E_EXITS,
        ),
        exits(E, 1, reduce_only=REDUCE_ONLY),
        Batch(
            orders=(exits(B, 1), exits(D, 1, reduce_only=REDUCE_ONLY)),
            after=(A_AND_E_EXITS,),
        ),
    ),
)
TWIN_CAPPED_EXITS_ONE_IN_A_BATCH_ANOTHER_WAITS_ON_LISTED_AGAIN = replace(
    TWIN_CAPPED_EXITS_ONE_IN_A_BATCH_ANOTHER_WAITS_ON,
    bookings=(
        exits(E, 1, reduce_only=REDUCE_ONLY),
        Batch(
            orders=(exits(A, 1), exits(E, 1, reduce_only=REDUCE_ONLY)),
            label=A_AND_E_EXITS,
        ),
        Batch(
            orders=(exits(B, 1), exits(D, 1, reduce_only=REDUCE_ONLY)),
            after=(A_AND_E_EXITS,),
        ),
    ),
)
TWIN_PLAIN_EXITS_ONE_AWAITED_LISTED_AGAIN = replace(
    TWIN_PLAIN_EXITS_ONE_AWAITED_BY_AN_ENTRY_OF_UNREAD_FILL,
    bookings=(
        exits(D, 1),
        market_entry(B, BUY, 1, label=B_ENTRY),
        exits(D, 1, after=(B_ENTRY,), label=D_EXIT),
        market_entry(A, BUY, 1, after=(D_EXIT,), label=A_ENTRY),
        closes(E, after=(A_ENTRY,)),
    ),
)
EXIT_OF_A_BATCH_BESIDE_AN_EARLIER_TAG_LISTED_AGAIN = replace(
    EXIT_OF_A_BATCH_BESIDE_AN_EARLIER_TAG_WAITING_ON_ITS_OWN_EXIT,
    bookings=(
        Batch(orders=(exits(A, 1, reduce_only=REDUCE_ONLY), closes(B), exits(E, 1))),
        exits(C, 1, reduce_only=REDUCE_ONLY, label=C_EXIT),
        Batch(orders=(exits(C, 1, reduce_only=REDUCE_ONLY), exits(D, 1), exits(E, 1))),
        exits(C, 1, after=(C_EXIT,)),
    ),
)
EARLIER_TAG_BESIDE_A_BATCH_ON_AN_UNREADABLE_POSITION = Scenario(
    held={A: 1, B: 1, C: 1, D: 1, E: -2},
    bookings=(
        exits(A, 1),
        Batch(orders=(exits(B, 1), exits(C, 1), exits(D, 1, reduce_only=REDUCE_ONLY))),
    ),
    venue=VenueOptions(positions_unreadable=True),
    end=EndState(shares={B: 1, C: 1, E: -2}, venue=0),
)
EARLIER_TAG_BESIDE_A_BATCH_ON_AN_UNREADABLE_POSITION_MIRRORED = Scenario(
    held={A: -1, B: -1, C: -1, D: -1, E: 2},
    bookings=EARLIER_TAG_BESIDE_A_BATCH_ON_AN_UNREADABLE_POSITION.bookings,
    venue=VenueOptions(positions_unreadable=True),
    end=EndState(shares={B: -1, C: -1, E: 2}, venue=0),
)
EARLIER_TAG_BESIDE_A_BATCH_WITH_NO_FREE_MARGIN = replace(
    EARLIER_TAG_BESIDE_A_BATCH_ON_AN_UNREADABLE_POSITION,
    venue=VenueOptions(no_free_margin=True),
)
EARLIER_TAG_BESIDE_A_BATCH_WITH_NO_FREE_MARGIN_MIRRORED = replace(
    EARLIER_TAG_BESIDE_A_BATCH_ON_AN_UNREADABLE_POSITION_MIRRORED,
    venue=VenueOptions(no_free_margin=True),
)
BATCH_BESIDE_A_CAPPED_EXIT_WAITING_ON_ANOTHER_SYMBOL = Scenario(
    held={A: 1, C: 2, D: 1, E: -1},
    bookings=(
        Batch(orders=(exits(D, 1, reduce_only=REDUCE_ONLY), exits(C, 2))),
        market_entry(B, BUY, 1, label=B_ENTRY, symbol=ETH),
        exits(A, 1, reduce_only=REDUCE_ONLY, after=(B_ENTRY,)),
    ),
    end=EndState(shares={E: -1}, venue=-1),
)
FILLS_ACROSS_A_POWER_OF_TEN = Scenario(
    held={A: 1},
    bookings=(market_entry(B, BUY, 1),),
    venue=VenueOptions(position_gone_before_first_order=True),
)

LIVE_CYCLES = {
    Judging.IN_ARRIVAL_ORDER: run_in_live_cycles,
    Judging.IN_REVERSE: partial(run_in_live_cycles, judging=Judging.IN_REVERSE),
}
BACKTEST = "backtest"
LIVE = "live cycles judged in arrival order"
LIVE_IN_REVERSE = "live cycles judged in reverse"
RUNNERS = {
    BACKTEST: run_in_backtest,
    LIVE: LIVE_CYCLES[Judging.IN_ARRIVAL_ORDER],
    LIVE_IN_REVERSE: LIVE_CYCLES[Judging.IN_REVERSE],
}


def _found(scenario: Scenario, name: str, runner: str) -> ParameterSet:
    return pytest.param(scenario, RUNNERS[runner], id=f"{name}, {runner}")


@pytest.mark.parametrize(
    ("scenario", "run"),
    [
        _found(
            REDUCE_ONLY_EXIT_BESIDE_THE_PLAIN_EXIT_IT_COUNTS_ON,
            "a reduce-only exit beside the plain exit it counts on",
            LIVE_IN_REVERSE,
        ),
        _found(
            ENTRY_AGAINST_THE_NET_BESIDE_AN_EARLIER_EXIT,
            "an entry against the net beside an earlier exit",
            LIVE_IN_REVERSE,
        ),
        *[
            _found(
                EXIT_SIZED_ON_AN_ENTRY_FILLED_SHORT,
                "an exit sized on an entry refused for margin",
                runner,
            )
            for runner in RUNNERS
        ],
        *[
            _found(
                EXIT_BEHIND_ONE_OF_TWO_ENTRIES_TAKING_ITS_POSITION,
                "an exit behind one of two entries taking its position",
                runner,
            )
            for runner in RUNNERS
        ],
        *[
            _found(
                EXIT_MOVED_AHEAD_OF_THE_BATCH_HOLDING_ITS_PLAIN_PART,
                "an exit moved ahead of the batch holding its plain part",
                runner,
            )
            for runner in RUNNERS
        ],
        _found(
            EXIT_IN_FLIGHT_BESIDE_AN_ENTRY_GROWING_ITS_SIDE,
            "an exit in flight beside an entry growing its side",
            LIVE_IN_REVERSE,
        ),
    ],
)
async def test_no_reduce_only_order_is_refused_for_the_position(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert_no_position_refusal(outcome)


@pytest.mark.parametrize(
    ("scenario", "run"),
    [
        *[
            _found(
                PLAIN_EXIT_BESIDE_A_REDUCE_ONLY_EXIT,
                "a plain exit beside a reduce-only exit",
                runner,
            )
            for runner in (LIVE, LIVE_IN_REVERSE)
        ],
        *[
            _found(
                ENTRY_WITH_THE_NET_BESIDE_AN_EARLIER_PLAIN_PART,
                "an entry with the net beside an earlier plain part",
                runner,
            )
            for runner in (LIVE, LIVE_IN_REVERSE)
        ],
    ],
)
async def test_no_plain_exit_meets_a_position_it_closes(scenario, run, outcomes):
    outcome = await outcomes.of(scenario, run)

    assert_nothing_plain_could_reduce(scenario, outcome)


@pytest.mark.parametrize(
    ("scenario", "run"),
    [
        *[
            _found(
                REDUCE_ONLY_EXIT_BOOKED_AHEAD_OF_THE_PLAIN_EXIT_IT_COUNTS_ON,
                "a reduce-only exit booked ahead of the plain exit it counts on",
                runner,
            )
            for runner in RUNNERS
        ],
        *[
            _found(
                EXITS_SHARING_THE_POSITION_WITHOUT_FREE_MARGIN,
                "exits sharing the position without free margin",
                runner,
            )
            for runner in RUNNERS
        ],
        *[
            _found(
                PLAIN_EXIT_BEHIND_A_PART_REFUSED_ONCE_THE_POSITION_IS_GONE,
                "a plain exit behind a part refused once the position is gone",
                runner,
            )
            for runner in RUNNERS
        ],
        *[
            _found(
                REDUCE_ONLY_EXIT_SHARING_ITS_SIDE_WITH_A_PLAIN_EXIT,
                "a reduce-only exit sharing its side with a plain exit",
                runner,
            )
            for runner in RUNNERS
        ],
        *[
            _found(
                OPPOSITE_EXITS_OF_A_POSITION_TAKEN_OFF,
                "opposite exits of a position taken off",
                runner,
            )
            for runner in RUNNERS
        ],
        *[
            _found(
                EXIT_IN_A_BATCH_BEHIND_AN_ENTRY_AGAINST_IT,
                "an exit in a batch behind an entry against it",
                runner,
            )
            for runner in RUNNERS
        ],
        *[
            _found(
                EXIT_BEHIND_AN_ENTRY_GROWING_A_POSITION_TAKEN_OFF,
                "an exit behind an entry growing a position taken off",
                runner,
            )
            for runner in RUNNERS
        ],
        *[
            _found(
                EXIT_APART_FROM_A_BATCH_OF_TWO_ENTRIES,
                "an exit apart from a batch of two entries",
                runner,
            )
            for runner in RUNNERS
        ],
        *[
            _found(
                REDUCE_ONLY_EXIT_BESIDE_AN_ENTRY_GROWING_ITS_SIDE,
                "a reduce-only exit beside an entry growing its side",
                runner,
            )
            for runner in RUNNERS
        ],
        *[
            _found(
                REDUCE_ONLY_EXITS_SHARING_A_POSITION_SHORT_OF_BOTH,
                "reduce-only exits sharing a position short of both",
                runner,
            )
            for runner in RUNNERS
        ],
    ],
)
async def test_every_booking_order_ends_alike(scenario, run):
    await assert_listing_independent(scenario, run)


@pytest.mark.parametrize("runner", list(RUNNERS))
@pytest.mark.parametrize(
    ("scenario", "listed"),
    [
        pytest.param(
            TWIN_PLAIN_EXITS_ONE_AWAITED_BY_AN_ENTRY_OF_UNREAD_FILL,
            TWIN_PLAIN_EXITS_ONE_AWAITED_LISTED_AGAIN,
            id="twin plain exits, one awaited by an entry of unread fill",
        ),
        pytest.param(
            EXIT_OF_A_BATCH_BESIDE_AN_EARLIER_TAG_WAITING_ON_ITS_OWN_EXIT,
            EXIT_OF_A_BATCH_BESIDE_AN_EARLIER_TAG_LISTED_AGAIN,
            id="an exit of a batch beside an earlier tag waiting on its own exit",
        ),
        pytest.param(
            TWIN_EXITS_ONE_AWAITED_BY_A_CAPPED_EXIT,
            TWIN_EXITS_ONE_AWAITED_BY_A_CAPPED_EXIT_LISTED_AGAIN,
            id="twin exits, one awaited by a capped exit",
        ),
        pytest.param(
            TWIN_CAPPED_EXITS_ONE_IN_A_BATCH_ANOTHER_WAITS_ON,
            TWIN_CAPPED_EXITS_ONE_IN_A_BATCH_ANOTHER_WAITS_ON_LISTED_AGAIN,
            id="twin capped exits, one in a batch another exit waits on",
        ),
    ],
)
async def test_the_listing_generation_drew_ends_alike(
    scenario, listed, runner, outcomes
):
    run = RUNNERS[runner]
    outcome = await outcomes.of(scenario, run)

    await assert_listing_ends_alike(scenario, listed, outcome, run)


@pytest.mark.parametrize("runner", list(RUNNERS))
async def test_a_capped_exit_waiting_on_a_batch_beside_its_twins_keeps_its_room(
    runner, outcomes
):
    outcome = await outcomes.of(
        TWIN_CAPPED_EXITS_ONE_IN_A_BATCH_ANOTHER_WAITS_ON, RUNNERS[runner]
    )

    assert calls_of(outcome) == [
        [(E, SELL, 1, REDUCE_ONLY), (A, SELL, 1, REDUCE_ONLY)],
        [(D, SELL, 1, REDUCE_ONLY)],
        [(B, SELL, 1, PLAIN)],
    ]


@pytest.mark.parametrize("runner", list(RUNNERS))
@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(
            EXIT_OF_A_BATCH_BESIDE_AN_EARLIER_TAG_WAITING_ON_ITS_OWN_EXIT,
            id="as drawn",
        ),
        pytest.param(
            EXIT_OF_A_BATCH_BESIDE_AN_EARLIER_TAG_LISTED_AGAIN, id="listed again"
        ),
    ],
)
async def test_a_batch_member_leaves_its_call_while_an_earlier_tag_outside_waits_for_the_room(
    scenario, runner, outcomes
):
    outcome = await outcomes.of(scenario, RUNNERS[runner])

    assert calls_of(outcome) == [
        [
            (A, SELL, 1, REDUCE_ONLY),
            (B, SELL, 1, REDUCE_ONLY),
            (E, SELL, 1, REDUCE_ONLY),
        ],
        [(C, SELL, 1, REDUCE_ONLY)],
        [(C, SELL, 1, REDUCE_ONLY)],
        [(C, SELL, 1, REDUCE_ONLY)],
        [(D, BUY, 1, PLAIN)],
        [(E, SELL, 1, PLAIN)],
    ]


@pytest.mark.parametrize("runner", list(RUNNERS))
async def test_a_batch_member_keeps_the_room_of_a_capped_exit_still_waiting(
    runner, outcomes
):
    outcome = await outcomes.of(
        BATCH_BESIDE_A_CAPPED_EXIT_WAITING_ON_ANOTHER_SYMBOL, RUNNERS[runner]
    )

    assert calls_of(outcome) == [
        [(D, SELL, 1, REDUCE_ONLY)],
        [(B, BUY, 1, PLAIN)],
        [(A, SELL, 1, REDUCE_ONLY)],
        [(C, SELL, 1, REDUCE_ONLY)],
        [(C, SELL, 1, PLAIN)],
    ]
    assert_scenario_delivered(
        BATCH_BESIDE_A_CAPPED_EXIT_WAITING_ON_ANOTHER_SYMBOL, outcome
    )


@pytest.mark.parametrize("runner", list(RUNNERS))
@pytest.mark.parametrize(
    ("scenario", "calls", "levels"),
    [
        pytest.param(
            EARLIER_TAG_BESIDE_A_BATCH_ON_AN_UNREADABLE_POSITION,
            [[(D, SELL, 1, REDUCE_ONLY)], [(A, SELL, 1, REDUCE_ONLY)]],
            ["WARNING"] * 3,
            id="the position unreadable",
        ),
        pytest.param(
            EARLIER_TAG_BESIDE_A_BATCH_ON_AN_UNREADABLE_POSITION_MIRRORED,
            [[(D, BUY, 1, REDUCE_ONLY)], [(A, BUY, 1, REDUCE_ONLY)]],
            ["WARNING"] * 3,
            id="the position unreadable, mirrored",
        ),
        pytest.param(
            EARLIER_TAG_BESIDE_A_BATCH_WITH_NO_FREE_MARGIN,
            [
                [(D, SELL, 1, REDUCE_ONLY)],
                [(A, SELL, 1, REDUCE_ONLY)],
                [(B, SELL, 1, PLAIN)],
                [(C, SELL, 1, PLAIN)],
            ],
            ["ERROR"] * 2,
            id="no free margin",
        ),
        pytest.param(
            EARLIER_TAG_BESIDE_A_BATCH_WITH_NO_FREE_MARGIN_MIRRORED,
            [
                [(D, BUY, 1, REDUCE_ONLY)],
                [(A, BUY, 1, REDUCE_ONLY)],
                [(B, BUY, 1, PLAIN)],
                [(C, BUY, 1, PLAIN)],
            ],
            ["ERROR"] * 2,
            id="no free margin, mirrored",
        ),
    ],
)
async def test_an_earlier_tag_keeps_its_room_from_a_batch_whose_plain_part_may_not_go(
    scenario, calls, levels, runner, outcomes
):
    outcome = await outcomes.of(scenario, RUNNERS[runner])

    assert calls_of(outcome) == calls
    assert_scenario_delivered(scenario, outcome)
    assert _levels_at_warning_and_above(outcome) == levels


@pytest.mark.parametrize("runner", list(RUNNERS))
@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(
            EARLIER_TAG_BESIDE_A_BATCH_ON_AN_UNREADABLE_POSITION,
            id="the position unreadable",
        ),
        pytest.param(
            EARLIER_TAG_BESIDE_A_BATCH_ON_AN_UNREADABLE_POSITION_MIRRORED,
            id="the position unreadable, mirrored",
        ),
        pytest.param(
            EARLIER_TAG_BESIDE_A_BATCH_WITH_NO_FREE_MARGIN, id="no free margin"
        ),
        pytest.param(
            EARLIER_TAG_BESIDE_A_BATCH_WITH_NO_FREE_MARGIN_MIRRORED,
            id="no free margin, mirrored",
        ),
    ],
)
async def test_an_earlier_tag_beside_a_batch_ends_alike_in_every_listing(
    scenario, runner
):
    await assert_listing_independent(scenario, RUNNERS[runner])


@pytest.mark.parametrize("runner", list(RUNNERS))
@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(
            TWIN_PLAIN_EXITS_ONE_AWAITED_BY_AN_ENTRY_OF_UNREAD_FILL,
            id="twin plain exits beside an entry of unread fill",
        ),
        pytest.param(
            TWIN_PLAIN_EXITS_ONE_AWAITED_LISTED_AGAIN,
            id="twin plain exits beside an entry of unread fill, listed again",
        ),
        pytest.param(
            CLOSE_BESIDE_AN_EARLIER_TAG_WAITING_ON_IT,
            id="a close beside an exit of an earlier tag waiting on it",
        ),
        pytest.param(
            EXIT_KEEPING_ROOM_FOR_EXITS_WAITING_ON_ONE_WITH_NONE,
            id="an exit keeping room for exits waiting on one with none",
        ),
        pytest.param(
            ENTRY_TAKING_A_CAPPED_EXITS_ROOM_BESIDE_ONE_GIVING_IT,
            id="an entry taking a capped exit's room beside one giving it",
        ),
        pytest.param(
            ENTRY_TAKING_A_CAPPED_EXITS_ROOM_BESIDE_AN_AWAITED_ONE,
            id="an entry taking a capped exit's room beside an awaited one",
        ),
        pytest.param(
            CAPPED_EXIT_BESIDE_ENTRIES_REFUSED_OR_FILLED_IN_PART,
            id="a capped exit beside entries refused or filled in part",
        ),
    ],
)
async def test_every_exit_is_delivered(scenario, runner, outcomes):
    outcome = await outcomes.of(scenario, RUNNERS[runner])

    assert_scenario_delivered(scenario, outcome)


async def test_an_entry_beside_an_exit_of_a_position_taken_off(outcomes):
    backtest = await outcomes.of(
        ENTRY_BESIDE_AN_EXIT_OF_A_POSITION_TAKEN_OFF, run_in_backtest
    )
    live = await outcomes.of(
        ENTRY_BESIDE_AN_EXIT_OF_A_POSITION_TAKEN_OFF, LIVE_CYCLES[Judging.IN_REVERSE]
    )

    assert_parity(ENTRY_BESIDE_AN_EXIT_OF_A_POSITION_TAKEN_OFF, backtest, live)


@pytest.mark.parametrize("judging", list(Judging))
async def test_an_exit_booked_after_nothing_beside_an_exit_behind_another(
    judging, outcomes
):
    backtest = await outcomes.of(
        EXIT_AFTER_NOTHING_BESIDE_AN_EXIT_BEHIND_ANOTHER, run_in_backtest
    )
    live = await outcomes.of(
        EXIT_AFTER_NOTHING_BESIDE_AN_EXIT_BEHIND_ANOTHER, LIVE_CYCLES[judging]
    )

    assert_parity(EXIT_AFTER_NOTHING_BESIDE_AN_EXIT_BEHIND_ANOTHER, backtest, live)


async def test_an_entry_after_a_close_moved_ahead_of_an_entry_resent(outcomes):
    backtest = await outcomes.of(
        ENTRY_AFTER_A_CLOSE_MOVED_AHEAD_OF_AN_ENTRY_RESENT, run_in_backtest
    )
    live = await outcomes.of(
        ENTRY_AFTER_A_CLOSE_MOVED_AHEAD_OF_AN_ENTRY_RESENT,
        LIVE_CYCLES[Judging.IN_ARRIVAL_ORDER],
    )

    assert_parity(ENTRY_AFTER_A_CLOSE_MOVED_AHEAD_OF_AN_ENTRY_RESENT, backtest, live)


async def test_fills_whose_execution_ids_cross_a_power_of_ten():
    _place_execution_ids_below_a_power_of_ten(OPENING_FILLS)

    outcome = await run_in_backtest(FILLS_ACROSS_A_POWER_OF_TEN)

    assert_conserved(FILLS_ACROSS_A_POWER_OF_TEN, outcome)


def _levels_at_warning_and_above(outcome: Outcome) -> list[str]:
    return [
        record.levelname
        for record in outcome.records
        if record.levelno >= logging.WARNING
    ]


def _place_execution_ids_below_a_power_of_ten(fills_ahead: int) -> None:
    _, drawn = new_execution_id_and_sequence()
    next_number = drawn + 1
    power = 10 ** len(str(next_number + fills_ahead + 1))
    for _ in range(power - fills_ahead - 1 - next_number):
        new_execution_id_and_sequence()
