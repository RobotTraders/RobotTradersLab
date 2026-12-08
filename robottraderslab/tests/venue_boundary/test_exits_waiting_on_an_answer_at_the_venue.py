import re
from dataclasses import replace
from functools import partial

import pytest
from venue_double_helpers import (
    BTC,
    BUY,
    SELL,
    Answer,
    FillsPart,
    Judging,
    OrderKind,
    OutsideClose,
    VenueOptions,
)
from venue_invariant_helpers import (
    assert_conserved,
    assert_end_state,
    assert_no_reducing_order_refused,
    assert_parity,
    assert_refused_exits_logged_at_error,
    assert_scenario_delivered,
    assert_sends,
)
from venue_scenario_helpers import (
    PLAIN,
    REDUCE_ONLY,
    STEPS_PER_UNIT,
    UNIT,
    A,
    B,
    C,
    Cancel,
    EndState,
    Scenario,
    closes,
    exits,
    market_entry,
    run_in_backtest,
    run_in_live_cycles,
    waiting_on_nothing,
)

MARKET = OrderKind.MARKET
CANCEL = OrderKind.CANCEL
A_CLOSE = "a close"
B_ENTRY = "b entry"
B_CANCEL = "b cancel"
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")

W1 = Scenario(
    held={A: 1, C: 2},
    bookings=(
        waiting_on_nothing(market_entry(B, SELL, 1)),
        closes(A),
        closes(C),
    ),
    end=EndState(shares={A: 0, B: -1, C: 0}, venue=-1),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, MARKET),),
        B: ((SELL, 1, PLAIN, MARKET),),
        C: ((SELL, 2, REDUCE_ONLY, MARKET),),
    },
    precedences=((A, B), (C, B)),
)
W2 = Scenario(
    held={A: 3},
    bookings=(
        market_entry(B, SELL, 2, label=B_ENTRY),
        exits(A, 2, after=(B_ENTRY,)),
    ),
    end=EndState(shares={A: 1, B: -2}, venue=-1),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, MARKET), (SELL, 1, PLAIN, MARKET)),
        B: ((SELL, 2, PLAIN, MARKET),),
    },
    precedences=((B, A),),
)
W2_ENTRY_FILLED_FOR_1 = replace(
    W2,
    venue=VenueOptions(answers={B: FillsPart(UNIT)}),
    end=EndState(shares={A: 1, B: -1}, venue=0),
    sends={
        A: ((SELL, 2, REDUCE_ONLY, MARKET),),
        B: ((SELL, 2, PLAIN, MARKET),),
    },
)
W2_ENTRY_REFUSED = replace(
    W2,
    venue=VenueOptions(answers={B: Answer.REFUSED}),
    end=EndState(shares={A: 1, B: 0}, venue=1),
    sends={
        A: ((SELL, 2, REDUCE_ONLY, MARKET),),
        B: ((SELL, 2, PLAIN, MARKET),),
    },
)
W2_ENTRY_FILL_UNREADABLE = replace(
    W2,
    venue=VenueOptions(answers={B: Answer.READS_NO_FILL}),
    end=EndState(shares={A: 1, B: -2}, venue=-1),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, MARKET), (SELL, 1, PLAIN, MARKET)),
        B: ((SELL, 2, PLAIN, MARKET),),
    },
)
W2_ENTRY_FILL_UNREADABLE_AND_THE_POSITION_TOO = replace(
    W2,
    venue=VenueOptions(answers={B: Answer.READS_NO_FILL}, positions_unreadable=True),
    end=EndState(shares={A: 2, B: -2}, venue=0),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, MARKET),),
        B: ((SELL, 2, PLAIN, MARKET),),
    },
)
W2_NET_FLIPPED = Scenario(
    held={A: 3},
    bookings=(
        market_entry(B, SELL, 5, label=B_ENTRY),
        exits(A, 2, after=(B_ENTRY,)),
    ),
    end=EndState(shares={A: 1, B: -5}, venue=-4),
    sends={
        A: ((SELL, 2, PLAIN, MARKET),),
        B: ((SELL, 5, PLAIN, MARKET),),
    },
    precedences=((B, A),),
)
W2_NET_FLIPPED_UNDER_A_REDUCE_ONLY_EXIT = replace(
    W2_NET_FLIPPED,
    bookings=(
        market_entry(B, SELL, 5, label=B_ENTRY),
        exits(A, 2, reduce_only=REDUCE_ONLY, after=(B_ENTRY,)),
    ),
    end=EndState(shares={A: 3, B: -5}, venue=-2),
    sends={B: ((SELL, 5, PLAIN, MARKET),)},
    precedences=(),
)
W3 = Scenario(
    held={A: 2, C: 1},
    bookings=(closes(A, label=A_CLOSE), exits(C, 1, after=(A_CLOSE,))),
    end=EndState(shares={A: 0, C: 0}, venue=0),
    sends={
        A: ((SELL, 2, REDUCE_ONLY, MARKET),),
        C: ((SELL, 1, REDUCE_ONLY, MARKET),),
    },
    precedences=((A, C),),
)
W4 = Scenario(
    held={A: 2},
    resting={B: 1},
    bookings=(Cancel(tag=B, label=B_CANCEL), exits(A, 2, after=(B_CANCEL,))),
    end=EndState(shares={A: 0}, venue=0),
    sends={
        A: ((SELL, 2, REDUCE_ONLY, MARKET),),
        B: ((BUY, 1, PLAIN, CANCEL),),
    },
    precedences=((B, A),),
)
W5 = Scenario(
    held={A: 3, B: -1},
    bookings=(closes(A),),
    end=EndState(shares={A: 0, B: 0}, venue=0),
    sends={A: ((SELL, 2, REDUCE_ONLY, MARKET),)},
    venue=VenueOptions(position_gone_before_first_order=True),
)
W6 = replace(
    W2,
    end=EndState(shares={A: 0, B: -2}, venue=-2),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, MARKET),),
        B: ((SELL, 2, PLAIN, MARKET),),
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
SCENARIOS_HOLDING_EVERY_INVARIANT = [
    pytest.param(W1, id="W1 T5 with only b's entry booked with after=()"),
    pytest.param(W2, id="W2 a's exit after b's entry, filled"),
    pytest.param(W2_ENTRY_FILLED_FOR_1, id="W2 a's exit after b's entry, filled for 1"),
    pytest.param(
        W2_ENTRY_REFUSED, id="W2 a's exit after b's entry, refused for margin"
    ),
    pytest.param(
        W2_ENTRY_FILL_UNREADABLE, id="W2 a's exit after b's entry, its fill unreadable"
    ),
    pytest.param(
        W2_ENTRY_FILL_UNREADABLE_AND_THE_POSITION_TOO,
        id="W2 a's exit after b's entry, its fill and the position unreadable",
    ),
    pytest.param(W2_NET_FLIPPED, id="W2 a's exit after b's entry of 5, filled"),
    pytest.param(
        W2_NET_FLIPPED_UNDER_A_REDUCE_ONLY_EXIT,
        id="W2 a's reduce-only exit after b's entry of 5, filled",
    ),
    pytest.param(W3, id="W3 c's exit after a's close"),
    pytest.param(W4, id="W4 a's exit after b's cancel"),
]
SCENARIOS_WITH_THE_POSITION_GONE_BEFORE_THE_SEND = [
    pytest.param(W5, id="W5 a's close"),
    pytest.param(W6, id="W6 a's exit after b's entry, filled"),
]


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", SCENARIOS_HOLDING_EVERY_INVARIANT)
async def test_the_venue_receives_what_lets_every_profile_end_as_booked(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert_scenario_delivered(scenario, outcome)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", SCENARIOS_HOLDING_EVERY_INVARIANT)
async def test_no_order_that_reduces_the_venue_is_refused(scenario, run, outcomes):
    outcome = await outcomes.of(scenario, run)

    assert_no_reducing_order_refused(scenario, outcome)


@pytest.mark.parametrize("judging", list(Judging))
@pytest.mark.parametrize(
    "scenario",
    [
        *SCENARIOS_HOLDING_EVERY_INVARIANT,
        pytest.param(W5, id="W5 the position gone before the send"),
        pytest.param(W6, id="W6 the position gone before the send of a staying exit"),
    ],
)
async def test_the_backtest_and_the_live_cycle_deliver_the_same(
    scenario, judging, outcomes
):
    backtest = await outcomes.of(scenario, run_in_backtest)
    live = await outcomes.of(scenario, LIVE_CYCLES[judging])

    assert_parity(scenario, backtest, live)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(
    ("scenario", "cut_units"),
    [
        pytest.param(
            W2_ENTRY_FILL_UNREADABLE_AND_THE_POSITION_TOO,
            1,
            id="the entry's fill unreadable and the position read failing",
        ),
        pytest.param(
            W2_NET_FLIPPED_UNDER_A_REDUCE_ONLY_EXIT,
            2,
            id="the net flipped under a reduce-only exit",
        ),
    ],
)
async def test_an_exit_cut_after_its_entry_answered(scenario, cut_units, run, outcomes):
    outcome = await outcomes.of(scenario, run)

    assert [
        record.levelname
        for record in outcome.records
        if A in record.getMessage() and _states_units(record.getMessage(), cut_units)
    ] == ["WARNING"]


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(
    ("scenario", "held_units"),
    [
        pytest.param(W5, 2, id="W5 a's close"),
        pytest.param(W6, 3, id="W6 a's exit after b's entry, filled"),
    ],
)
async def test_the_shares_add_up_once_the_position_is_gone_before_the_send(
    scenario, held_units, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert outcome.outside_closes == (
        OutsideClose(symbol=BTC, steps=held_units * STEPS_PER_UNIT),
    )
    assert_conserved(scenario, outcome)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", SCENARIOS_WITH_THE_POSITION_GONE_BEFORE_THE_SEND)
async def test_an_exit_refused_once_the_position_is_gone_before_the_send(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert_refused_exits_logged_at_error(scenario, outcome)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", SCENARIOS_WITH_THE_POSITION_GONE_BEFORE_THE_SEND)
async def test_every_profile_ends_as_booked_once_the_position_is_gone_before_the_send(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert_end_state(scenario, outcome)
    assert_sends(scenario, outcome)


def _states_units(message: str, units: int) -> bool:
    return units * UNIT in {float(number) for number in NUMBER.findall(message)}
