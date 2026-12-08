import logging
import re
from functools import partial

import pytest
from venue_double_helpers import (
    BTC,
    BUY,
    ETH,
    SELL,
    Arrival,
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
    STEPS_PER_UNIT,
    TAKE_PROFIT_PRICE,
    UNIT,
    A,
    B,
    Batch,
    C,
    EndState,
    Outcome,
    RestingOrder,
    Scenario,
    calls_of,
    closes_position,
    exits,
    market_entry,
    resting_exit,
    run_in_backtest,
    run_in_live_cycles,
)

from robottraderslab import Symbol
from robottraderslab.exchanges import OrderSide
from robottraderslab.strategies import PositionSide

MARKET = OrderKind.MARKET
LIMIT = OrderKind.LIMIT
B_ENTRY = "b entry"
STOP_PRICE = 90.0
MINIMUM_ORDER_VALUE = 200.0
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")

EXIT_ON_A_SYMBOL_THE_TRACKER_CANNOT_ANCHOR = Scenario(
    held={A: 2},
    unreported=1,
    bookings=(
        market_entry(B, SELL, 5, label=B_ENTRY),
        exits(A, 2, after=(B_ENTRY,)),
    ),
    end=EndState(shares={A: 2, B: -5}, venue=-2),
    sends={B: ((SELL, 5, PLAIN, MARKET),)},
)
EXIT_ON_AN_ACCOUNT_DECLARING_NO_POSITIONS = Scenario(
    held={A: 2, B: -1},
    positions_declared=False,
    bookings=(exits(A, 2),),
    end=EndState(shares={A: 0, B: -1}, venue=-1),
    sends={A: ((SELL, 1, REDUCE_ONLY, MARKET), (SELL, 1, PLAIN, MARKET))},
)
EXIT_ON_AN_ACCOUNT_WHOSE_POSITIONS_CANNOT_BE_READ = Scenario(
    held={A: 2, B: -1},
    positions_declared=False,
    bookings=(exits(A, 2),),
    end=EndState(shares={A: 2, B: -1}, venue=1),
    sends={A: ((SELL, 2, REDUCE_ONLY, MARKET),)},
    venue=VenueOptions(positions_unreadable=True),
)
EXIT_WHOSE_PLAIN_PART_IS_UNDER_THE_MINIMUM_ORDER_VALUE = Scenario(
    held={A: 2},
    minimum_order_value=MINIMUM_ORDER_VALUE,
    bookings=(resting_exit(A, PositionSide.LONG, 3, reduce_only=PLAIN),),
    end=EndState(shares={A: 2}, venue=2, resting=(RestingOrder(A, SELL, 2),)),
    sends={A: ((SELL, 2, REDUCE_ONLY, LIMIT),)},
)
EXIT_CARRYING_A_STOP_LOSS_AND_A_CALLBACK = Scenario(
    held={A: 2, B: -1},
    bookings=(
        exits(A, 2, stop_loss=STOP_PRICE, take_profit=TAKE_PROFIT_PRICE, notified=True),
    ),
    end=EndState(shares={A: 0, B: -1}, venue=-1),
    sends={A: ((SELL, 1, REDUCE_ONLY, MARKET), (SELL, 1, PLAIN, MARKET))},
)
EXITS_SIZED_FROM_THE_ANSWER_TO_AN_ENTRY = Scenario(
    held={A: 2, C: 2},
    bookings=(
        market_entry(B, SELL, 2, label=B_ENTRY),
        exits(A, 1, after=(B_ENTRY,)),
        exits(C, 1, after=(B_ENTRY,)),
    ),
    end=EndState(shares={A: 1, B: -2, C: 1}, venue=0),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, MARKET),),
        B: ((SELL, 2, PLAIN, MARKET),),
        C: ((SELL, 1, REDUCE_ONLY, MARKET),),
    },
    precedences=((B, A), (B, C)),
)
EXITS_OF_TWO_SYMBOLS_EACH_BEHIND_AN_ENTRY_AGAINST_ITS_POSITION = Scenario(
    held={A: 3},
    eth_held={A: 3},
    bookings=(
        market_entry(B, SELL, 2, symbol=ETH),
        market_entry(B, SELL, 2),
        Batch(
            orders=(
                exits(A, 3, reduce_only=REDUCE_ONLY),
                exits(A, 3, reduce_only=REDUCE_ONLY, symbol=ETH),
            )
        ),
    ),
    end=EndState(shares={A: 0, B: -2}, venue=-2),
)
PLAIN_EXIT_AND_ENTRY_IN_EXIT_ONLY_MODE = Scenario(
    held={A: 2},
    resting={B: 1},
    bookings=(market_entry(C, BUY, 1), exits(A, 3)),
    end=EndState(shares={}, venue=0),
    sends={
        A: ((SELL, 2, REDUCE_ONLY, MARKET),),
        B: ((BUY, 1, PLAIN, OrderKind.CANCEL),),
    },
    restricted_to_exits=True,
)
EXIT_ONLY_EXIT_OVER_THE_POSITION = Scenario(
    held={A: 2},
    bookings=(exits(A, 3),),
    end=EndState(shares={A: 0}, venue=0),
    sends={A: ((SELL, 2, REDUCE_ONLY, MARKET),)},
    restricted_to_exits=True,
)
EXIT_ONLY_PLAIN_SELL_OVER_THE_POSITION = Scenario(
    held={A: 2},
    bookings=(market_entry(B, SELL, 3),),
    end=EndState(shares={A: 2, B: -2}, venue=0),
    sends={B: ((SELL, 2, REDUCE_ONLY, MARKET),)},
    restricted_to_exits=True,
)
EXIT_ONLY_EXITS_SHORT_OF_THE_POSITION = Scenario(
    held={A: 1, B: -1, C: 2},
    bookings=(exits(C, 2), exits(A, 1)),
    end=EndState(shares={A: 0, B: -1, C: 1}, venue=0),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, MARKET),),
        C: ((SELL, 1, REDUCE_ONLY, MARKET),),
    },
    restricted_to_exits=True,
)
EXIT_ONLY_EXITS_SHORT_OF_THE_POSITION_IN_ONE_BATCH = Scenario(
    held={A: 1, B: -1, C: 2},
    bookings=(Batch(orders=(exits(C, 2), exits(A, 1))),),
    end=EndState(shares={A: 0, B: -1, C: 1}, venue=0),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, MARKET),),
        C: ((SELL, 1, REDUCE_ONLY, MARKET),),
    },
    restricted_to_exits=True,
)
EXIT_ONLY_EXIT_BEHIND_A_CLOSE_OF_A_SHARE = Scenario(
    held={A: 2, B: 2},
    bookings=(closes_position(A, 0.5), exits(B, 2)),
    end=EndState(shares={A: 0, B: 0}, venue=0),
    sends={
        A: ((SELL, 2, REDUCE_ONLY, MARKET),),
        B: ((SELL, 2, REDUCE_ONLY, MARKET),),
    },
    restricted_to_exits=True,
)
EXIT_ONLY_ON_A_FLAT_NET = Scenario(
    held={A: 1, B: -1},
    bookings=(
        exits(A, 1, reduce_only=REDUCE_ONLY),
        exits(B, 1),
        market_entry(C, BUY, 1),
    ),
    end=EndState(shares={A: 1, B: -1}, venue=0),
    sends={},
    restricted_to_exits=True,
)

LIVE_CYCLES = {
    Judging.IN_ARRIVAL_ORDER: run_in_live_cycles,
    Judging.IN_REVERSE: partial(run_in_live_cycles, judging=Judging.IN_REVERSE),
}
LIVE_RUNNERS = [
    pytest.param(
        LIVE_CYCLES[Judging.IN_ARRIVAL_ORDER],
        id="live cycles judged in arrival order",
    ),
    pytest.param(LIVE_CYCLES[Judging.IN_REVERSE], id="live cycles judged in reverse"),
]
RUNNERS = [pytest.param(run_in_backtest, id="backtest"), *LIVE_RUNNERS]
SCENARIOS_OF_BOTH_RUNNERS = [
    pytest.param(
        EXIT_ON_A_SYMBOL_THE_TRACKER_CANNOT_ANCHOR,
        id="an exit on a symbol the tracker cannot anchor",
    ),
    pytest.param(
        EXIT_ON_AN_ACCOUNT_DECLARING_NO_POSITIONS,
        id="an exit on an account declaring no positions",
    ),
    pytest.param(
        EXIT_ON_AN_ACCOUNT_WHOSE_POSITIONS_CANNOT_BE_READ,
        id="an exit on an account whose positions cannot be read",
    ),
    pytest.param(
        EXIT_WHOSE_PLAIN_PART_IS_UNDER_THE_MINIMUM_ORDER_VALUE,
        id="an exit whose plain part is under the minimum order value",
    ),
    pytest.param(
        EXIT_CARRYING_A_STOP_LOSS_AND_A_CALLBACK,
        id="an exit carrying a stop-loss and a callback",
    ),
    pytest.param(
        EXITS_SIZED_FROM_THE_ANSWER_TO_AN_ENTRY,
        id="two exits sized from the answer to an entry",
    ),
    pytest.param(
        EXITS_OF_TWO_SYMBOLS_EACH_BEHIND_AN_ENTRY_AGAINST_ITS_POSITION,
        id="exits of two symbols each behind an entry against its position",
    ),
]
CALLS_OF_SYMBOLS_RESTRICTED_TO_EXITS = [
    pytest.param(
        EXIT_ONLY_EXIT_OVER_THE_POSITION,
        [[(A, SELL, 2, REDUCE_ONLY)]],
        id="an exit over the position",
    ),
    pytest.param(
        EXIT_ONLY_PLAIN_SELL_OVER_THE_POSITION,
        [[(B, SELL, 2, REDUCE_ONLY)]],
        id="a plain sell over the position",
    ),
    pytest.param(
        EXIT_ONLY_EXITS_SHORT_OF_THE_POSITION,
        [[(A, SELL, 1, REDUCE_ONLY)], [(C, SELL, 1, REDUCE_ONLY)]],
        id="two exits short of the position",
    ),
    pytest.param(
        EXIT_ONLY_EXITS_SHORT_OF_THE_POSITION_IN_ONE_BATCH,
        [[(A, SELL, 1, REDUCE_ONLY), (C, SELL, 1, REDUCE_ONLY)]],
        id="two exits short of the position in one batch",
    ),
    pytest.param(
        EXIT_ONLY_EXIT_BEHIND_A_CLOSE_OF_A_SHARE,
        [[(A, SELL, 2, REDUCE_ONLY)], [(B, SELL, 2, REDUCE_ONLY)]],
        id="an exit behind a close of a share",
    ),
    pytest.param(
        EXIT_ONLY_ON_A_FLAT_NET,
        [],
        id="two exits and an entry on a flat net",
    ),
]
EXITS_SHORT_OF_A_POSITION_RESTRICTED_TO_EXITS = [
    pytest.param(
        EXIT_ONLY_EXITS_SHORT_OF_THE_POSITION, id="two exits short of the position"
    ),
    pytest.param(
        EXIT_ONLY_EXITS_SHORT_OF_THE_POSITION_IN_ONE_BATCH,
        id="two exits short of the position in one batch",
    ),
]
SCENARIOS_RESTRICTED_TO_EXITS = [
    pytest.param(EXIT_ONLY_EXIT_OVER_THE_POSITION, id="an exit over the position"),
    pytest.param(
        EXIT_ONLY_PLAIN_SELL_OVER_THE_POSITION, id="a plain sell over the position"
    ),
    *EXITS_SHORT_OF_A_POSITION_RESTRICTED_TO_EXITS,
    pytest.param(
        EXIT_ONLY_EXIT_BEHIND_A_CLOSE_OF_A_SHARE, id="an exit behind a close of a share"
    ),
    pytest.param(EXIT_ONLY_ON_A_FLAT_NET, id="two exits and an entry on a flat net"),
]


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", SCENARIOS_OF_BOTH_RUNNERS)
async def test_the_venue_receives_what_lets_every_profile_end_as_booked(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert_scenario_delivered(scenario, outcome)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", SCENARIOS_OF_BOTH_RUNNERS)
async def test_the_invariants_of_one_run_hold(scenario, run, outcomes):
    outcome = await outcomes.of(scenario, run)

    assert_invariants_of_one_run(scenario, outcome)


@pytest.mark.parametrize("judging", list(Judging))
@pytest.mark.parametrize("scenario", SCENARIOS_OF_BOTH_RUNNERS)
async def test_the_backtest_and_the_live_cycle_deliver_the_same(
    scenario, judging, outcomes
):
    backtest = await outcomes.of(scenario, run_in_backtest)
    live = await outcomes.of(scenario, LIVE_CYCLES[judging])

    assert_parity(scenario, backtest, live)


@pytest.mark.parametrize("run", RUNNERS)
async def test_every_booking_order_of_exits_of_two_symbols_ends_alike(run):
    await assert_listing_independent(
        EXITS_OF_TWO_SYMBOLS_EACH_BEHIND_AN_ENTRY_AGAINST_ITS_POSITION, run
    )


@pytest.mark.parametrize("run", RUNNERS)
async def test_an_exit_on_a_symbol_the_tracker_cannot_anchor_is_cut_with_a_warning(
    run, outcomes
):
    outcome = await outcomes.of(EXIT_ON_A_SYMBOL_THE_TRACKER_CANNOT_ANCHOR, run)

    assert _levels_naming(outcome.records, A, 2) == ["WARNING"]


@pytest.mark.parametrize("run", RUNNERS)
async def test_an_account_declaring_no_positions_is_read_once(run, outcomes):
    outcome = await outcomes.of(EXIT_ON_AN_ACCOUNT_DECLARING_NO_POSITIONS, run)

    assert outcome.position_reads == 1


@pytest.mark.parametrize("run", RUNNERS)
async def test_a_failed_read_of_the_positions_is_warned_and_the_refused_exit_logged(
    run, outcomes
):
    outcome = await outcomes.of(EXIT_ON_AN_ACCOUNT_WHOSE_POSITIONS_CANNOT_BE_READ, run)

    assert [
        record.levelname
        for record in outcome.records
        if "could not be read" in record.getMessage()
    ] == ["WARNING"]
    assert [
        record.levelname
        for record in outcome.records
        if record.levelno >= logging.ERROR and A in record.getMessage()
    ] == ["ERROR"]


@pytest.mark.parametrize("run", RUNNERS)
async def test_a_plain_part_under_the_minimum_order_value_is_reported_as_a_denied_exit(
    run, outcomes
):
    outcome = await outcomes.of(
        EXIT_WHOSE_PLAIN_PART_IS_UNDER_THE_MINIMUM_ORDER_VALUE, run
    )

    assert [
        record.levelname
        for record in outcome.records
        if A in record.getMessage() and "minimum order value" in record.getMessage()
    ] == ["ERROR"]


@pytest.mark.parametrize("run", RUNNERS)
async def test_the_reduce_only_part_keeps_the_protections_and_the_callback(
    run, outcomes
):
    outcome = await outcomes.of(EXIT_CARRYING_A_STOP_LOSS_AND_A_CALLBACK, run)

    assert [
        (arrival.reduce_only, arrival.stop_loss, arrival.take_profit)
        for arrival in outcome.arrivals
    ] == [(True, STOP_PRICE, TAKE_PROFIT_PRICE), (False, None, None)]
    assert outcome.notified == ((A, STEPS_PER_UNIT),)


@pytest.mark.parametrize("run", RUNNERS)
async def test_a_cycle_holding_exits_sized_from_an_answer_reads_each_fill_once(
    run, outcomes
):
    outcome = await outcomes.of(EXITS_SIZED_FROM_THE_ANSWER_TO_AN_ENTRY, run)

    assert sorted(outcome.fill_reads.values()) == [1, 1, 1]


@pytest.mark.parametrize("run", RUNNERS)
async def test_exits_of_two_symbols_are_each_sized_from_their_own_position(
    run, outcomes
):
    outcome = await outcomes.of(
        EXITS_OF_TWO_SYMBOLS_EACH_BEHIND_AN_ENTRY_AGAINST_ITS_POSITION, run
    )

    assert _sent_on_each_symbol(outcome) == {
        symbol: [(A, SELL, 3, REDUCE_ONLY), (B, SELL, 2, PLAIN)]
        for symbol in (BTC, ETH)
    }
    assert outcome.eth_venue_steps == -2 * STEPS_PER_UNIT


@pytest.mark.parametrize("run", LIVE_RUNNERS)
async def test_a_symbol_restricted_to_exits_drops_the_entry_caps_the_exit_and_cancels_what_could_open(
    run, outcomes
):
    outcome = await outcomes.of(PLAIN_EXIT_AND_ENTRY_IN_EXIT_ONLY_MODE, run)

    assert_scenario_delivered(PLAIN_EXIT_AND_ENTRY_IN_EXIT_ONLY_MODE, outcome)
    assert_invariants_of_one_run(PLAIN_EXIT_AND_ENTRY_IN_EXIT_ONLY_MODE, outcome)


@pytest.mark.parametrize("run", LIVE_RUNNERS)
@pytest.mark.parametrize(("scenario", "calls"), CALLS_OF_SYMBOLS_RESTRICTED_TO_EXITS)
async def test_the_calls_the_venue_receives_on_a_symbol_restricted_to_exits(
    scenario, calls, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert calls_of(outcome) == calls


@pytest.mark.parametrize("run", LIVE_RUNNERS)
@pytest.mark.parametrize("scenario", SCENARIOS_RESTRICTED_TO_EXITS)
async def test_a_symbol_restricted_to_exits_ends_as_its_exits_leave_it(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert_scenario_delivered(scenario, outcome)


@pytest.mark.parametrize("run", LIVE_RUNNERS)
@pytest.mark.parametrize("scenario", SCENARIOS_RESTRICTED_TO_EXITS)
async def test_the_invariants_of_one_run_hold_on_a_symbol_restricted_to_exits(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert_invariants_of_one_run(scenario, outcome)


@pytest.mark.parametrize("run", LIVE_RUNNERS)
@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(
            PLAIN_EXIT_AND_ENTRY_IN_EXIT_ONLY_MODE,
            id="a plain exit and an entry beside a resting entry",
        ),
        *SCENARIOS_RESTRICTED_TO_EXITS,
    ],
)
async def test_every_order_on_a_symbol_restricted_to_exits_reaches_the_venue_reduce_only(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert _plain_orders_on_btc(outcome) == []


@pytest.mark.parametrize("run", LIVE_RUNNERS)
async def test_a_reduce_only_exit_on_a_flat_net_restricted_to_exits_is_cut_with_a_warning(
    run, outcomes
):
    outcome = await outcomes.of(EXIT_ONLY_ON_A_FLAT_NET, run)

    assert _levels_naming(outcome.records, A, 1) == ["WARNING"]


@pytest.mark.parametrize("run", LIVE_RUNNERS)
@pytest.mark.parametrize("scenario", EXITS_SHORT_OF_A_POSITION_RESTRICTED_TO_EXITS)
async def test_every_booking_order_of_exits_short_of_a_position_restricted_to_exits_ends_alike(
    scenario, run
):
    await assert_listing_independent(scenario, run)


@pytest.mark.parametrize("run", LIVE_RUNNERS)
@pytest.mark.parametrize("scenario", EXITS_SHORT_OF_A_POSITION_RESTRICTED_TO_EXITS)
async def test_the_exit_of_the_later_tag_short_of_a_position_restricted_to_exits_is_cut_with_a_warning(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert _levels_naming(outcome.records, C, 1) == ["WARNING"]


def _plain_orders_on_btc(outcome: Outcome) -> list[Arrival]:
    return [
        arrival
        for arrival in outcome.arrivals
        if arrival.symbol == BTC
        and not arrival.reduce_only
        and arrival.kind is not OrderKind.CANCEL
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


def _sent_on_each_symbol(
    outcome: Outcome,
) -> dict[Symbol, list[tuple[str | None, OrderSide, float, bool]]]:
    sent: dict[Symbol, list[tuple[str | None, OrderSide, float, bool]]] = {}
    for arrival in outcome.arrivals:
        sent.setdefault(arrival.symbol, []).append(
            (
                arrival.tag,
                arrival.side,
                arrival.steps / STEPS_PER_UNIT,
                arrival.reduce_only,
            )
        )
    return sent
