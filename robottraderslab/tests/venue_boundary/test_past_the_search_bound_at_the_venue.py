from dataclasses import replace
from functools import partial
from itertools import chain, permutations, product

import pytest
from _pytest.mark import ParameterSet
from venue_double_helpers import BUY, ETH, SELL, Judging, OrderKind, VenueOptions
from venue_invariant_helpers import assert_listing_ends_alike, assert_scenario_delivered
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
    RestingOrder,
    Scenario,
    calls_of,
    exits,
    market_entry,
    resting_exit,
    run_in_backtest,
    run_in_live_cycles,
)

from robottraderslab.strategies import PositionSide
from robottraderslab_core.exchanges import OrderSide

pytestmark = pytest.mark.looptime

LONG = PositionSide.LONG
SHORT = PositionSide.SHORT
TRIGGER = OrderKind.TRIGGER
PADDING = 8
TRIGGER_PADDING = 6
DECIDING = 3

B_FIRST = "b first"
B_SECOND = "b second"
E_FIRST = "e first"
E_SECOND = "e second"
TEN_HELD = {A: 2, B: -2, C: 2, D: -2, E: 1}
TEN_MARKET_ORDERS_ON_ONE_SYMBOL = Scenario(
    held=TEN_HELD,
    bookings=(
        exits(A, 2),
        exits(B, 2, reduce_only=REDUCE_ONLY),
        exits(C, 2, reduce_only=REDUCE_ONLY),
        exits(D, 2),
        exits(E, 1, reduce_only=REDUCE_ONLY),
        market_entry(A, BUY, 1, after=()),
        market_entry(B, SELL, 1, after=()),
        market_entry(C, SELL, 1, after=()),
        market_entry(D, BUY, 1, after=()),
        market_entry(E, SELL, 1, after=()),
    ),
    end=EndState(shares={A: 1, B: -1, C: -1, D: 1, E: -1}, venue=-1),
)
TWELVE_MARKET_ORDERS_ON_ONE_SYMBOL = replace(
    TEN_MARKET_ORDERS_ON_ONE_SYMBOL,
    bookings=(
        *TEN_MARKET_ORDERS_ON_ONE_SYMBOL.bookings,
        market_entry(A, SELL, 2, after=()),
        market_entry(B, BUY, 2, after=()),
    ),
    end=EndState(shares={A: -1, B: 1, C: -1, D: 1, E: -1}, venue=-1),
)
FIFTEEN_MARKET_ORDERS_ON_ONE_SYMBOL = replace(
    TWELVE_MARKET_ORDERS_ON_ONE_SYMBOL,
    bookings=(
        *TWELVE_MARKET_ORDERS_ON_ONE_SYMBOL.bookings,
        market_entry(C, BUY, 1, after=()),
        market_entry(D, SELL, 3, after=()),
        market_entry(E, BUY, 2, after=()),
    ),
    end=EndState(shares={A: -1, B: 1, D: -2, E: 1}, venue=-1),
)
FIFTEEN_MARKET_ORDERS_ON_ONE_SYMBOL_THE_POSITION_GONE = replace(
    FIFTEEN_MARKET_ORDERS_ON_ONE_SYMBOL,
    venue=VenueOptions(position_gone_before_first_order=True),
)
TRIGGER_EXIT_BESIDE_A_BATCH_OF_ENTRIES_WEIGHED_WHOLE = Scenario(
    held={D: -2, C: 3, B: 2},
    bookings=(
        resting_exit(C, LONG, 2, kind=TRIGGER),
        exits(D, 1, reduce_only=REDUCE_ONLY),
        market_entry(C, SELL, 1),
        exits(B, 2, reduce_only=REDUCE_ONLY),
        Batch(
            orders=(
                resting_exit(D, SHORT, 1),
                market_entry(B, SELL, 1),
                market_entry(C, BUY, 2),
            ),
            after=(),
        ),
    ),
    end=EndState(
        shares={B: -1, C: 4, D: -1},
        venue=2,
        resting=(RestingOrder(C, SELL, 2, kind=TRIGGER),),
    ),
)
NINE_CHAINED_EXITS_BESIDE_TWO_RESTING_EXITS = Scenario(
    held={B: -3, E: 3, A: -3, C: 2},
    bookings=(
        exits(B, 1, after=(), label=B_FIRST),
        exits(B, 1, reduce_only=REDUCE_ONLY, after=(B_FIRST,), label=B_SECOND),
        exits(B, 1, reduce_only=REDUCE_ONLY, after=(B_SECOND,)),
        exits(E, 1, after=(), label=E_FIRST),
        exits(E, 1, reduce_only=REDUCE_ONLY, after=(E_FIRST,), label=E_SECOND),
        exits(E, 1, reduce_only=REDUCE_ONLY, after=(E_SECOND,)),
        exits(A, 1, reduce_only=REDUCE_ONLY, after=()),
        exits(A, 1, reduce_only=REDUCE_ONLY),
        exits(A, 1, reduce_only=REDUCE_ONLY),
        resting_exit(C, LONG, 1, kind=TRIGGER, after=()),
        resting_exit(B, SHORT, 1),
    ),
    end=EndState(shares={A: -1, B: -2, C: 2, E: 1}, venue=0),
)
NINE_ORDERS_WHOSE_COMPLETIONS_PASS_THE_STATES_WEIGHED = Scenario(
    held={A: 3, B: -3, C: 2, D: -2},
    bookings=(
        exits(A, 3, reduce_only=REDUCE_ONLY),
        exits(B, 3, reduce_only=REDUCE_ONLY),
        exits(C, 2),
        exits(D, 2),
        market_entry(E, BUY, 3),
        market_entry(E, SELL, 3),
        market_entry(A, SELL, 3),
        market_entry(B, BUY, 3),
        market_entry(C, SELL, 3),
    ),
    end=EndState(shares={A: -3, B: 3, C: -3}, venue=-3),
)
CAPPED_EXIT_GIVEN_ROOM_BESIDE_A_PLAIN_EXIT = Scenario(
    held={A: 1, C: 1, B: -2},
    bookings=(
        exits(A, 1),
        exits(C, 1, reduce_only=REDUCE_ONLY),
        market_entry(D, BUY, 1),
    ),
    end=EndState(shares={B: -2, D: 1}, venue=-1),
)
CAPPED_EXIT_GIVEN_ROOM_BESIDE_ENTRIES_ON_ANOTHER_SYMBOL = replace(
    CAPPED_EXIT_GIVEN_ROOM_BESIDE_A_PLAIN_EXIT,
    bookings=(
        *CAPPED_EXIT_GIVEN_ROOM_BESIDE_A_PLAIN_EXIT.bookings,
        *(
            market_entry(E, side, 1, after=(), symbol=ETH)
            for side in (SELL, BUY) * (PADDING // 2)
        ),
    ),
)
CAPPED_EXIT_GIVEN_ROOM_BESIDE_ENTRIES_OF_BOTH_SIDES = replace(
    CAPPED_EXIT_GIVEN_ROOM_BESIDE_A_PLAIN_EXIT,
    bookings=(
        *CAPPED_EXIT_GIVEN_ROOM_BESIDE_A_PLAIN_EXIT.bookings,
        *(market_entry(E, side, 1, after=()) for side in (SELL, BUY) * (PADDING // 2)),
    ),
)
CAPPED_EXIT_GIVEN_ROOM_BESIDE_SELLS = replace(
    CAPPED_EXIT_GIVEN_ROOM_BESIDE_A_PLAIN_EXIT,
    bookings=(
        *CAPPED_EXIT_GIVEN_ROOM_BESIDE_A_PLAIN_EXIT.bookings,
        *(market_entry(E, SELL, 1, after=()) for _ in range(PADDING)),
    ),
    end=EndState(shares={B: -2, D: 1, E: -8}, venue=-9),
)
CAPPED_EXIT_GIVEN_ROOM_BESIDE_A_TRIGGER_AND_ENTRIES_ON_ANOTHER_SYMBOL = replace(
    CAPPED_EXIT_GIVEN_ROOM_BESIDE_A_PLAIN_EXIT,
    bookings=(
        *CAPPED_EXIT_GIVEN_ROOM_BESIDE_A_PLAIN_EXIT.bookings,
        *(
            market_entry(E, side, 1, after=(), symbol=ETH)
            for side in (SELL, BUY) * (TRIGGER_PADDING // 2)
        ),
        resting_exit(B, SHORT, 1, kind=TRIGGER),
    ),
    end=EndState(shares={B: -1, D: 1}, venue=0),
    later_prices=(90.0,),
)
PAST_THE_BOUND = {
    "ten market orders on one symbol": TEN_MARKET_ORDERS_ON_ONE_SYMBOL,
    "twelve market orders on one symbol": TWELVE_MARKET_ORDERS_ON_ONE_SYMBOL,
    "fifteen market orders on one symbol": FIFTEEN_MARKET_ORDERS_ON_ONE_SYMBOL,
    "fifteen market orders on one symbol, the position gone": (
        FIFTEEN_MARKET_ORDERS_ON_ONE_SYMBOL_THE_POSITION_GONE
    ),
    "nine orders whose completions pass the states weighed": (
        NINE_ORDERS_WHOSE_COMPLETIONS_PASS_THE_STATES_WEIGHED
    ),
    "a capped exit given room beside entries on another symbol": (
        CAPPED_EXIT_GIVEN_ROOM_BESIDE_ENTRIES_ON_ANOTHER_SYMBOL
    ),
    "a capped exit given room beside entries of both sides": (
        CAPPED_EXIT_GIVEN_ROOM_BESIDE_ENTRIES_OF_BOTH_SIDES
    ),
    "a capped exit given room beside sells": CAPPED_EXIT_GIVEN_ROOM_BESIDE_SELLS,
    "a capped exit given room beside a trigger and entries on another symbol": (
        CAPPED_EXIT_GIVEN_ROOM_BESIDE_A_TRIGGER_AND_ENTRIES_ON_ANOTHER_SYMBOL
    ),
}
IN_ONLY_ITS_OWN_LISTING = {
    "nine chained exits beside two resting exits": (
        NINE_CHAINED_EXITS_BESIDE_TWO_RESTING_EXITS
    ),
    "a trigger exit beside a batch of entries, weighed whole": (
        TRIGGER_EXIT_BESIDE_A_BATCH_OF_ENTRIES_WEIGHED_WHOLE
    ),
}
BACKTEST = "backtest"
RUNNERS = {
    BACKTEST: run_in_backtest,
    "live cycles judged in arrival order": run_in_live_cycles,
    "live cycles judged in reverse": partial(
        run_in_live_cycles, judging=Judging.IN_REVERSE
    ),
}


def _alone(
    *orders: tuple[str, OrderSide, float, bool],
) -> list[list[tuple[str, OrderSide, float, bool]]]:
    return [[order] for order in orders]


READS_OF_THE_LATER_CANDLE = {
    "a capped exit given room beside a trigger and entries on another symbol": 1,
}
CALLS = {
    "ten market orders on one symbol": (
        _alone(
            (C, SELL, 1, REDUCE_ONLY),
            (A, BUY, 1, PLAIN),
            (C, SELL, 1, REDUCE_ONLY),
            (B, SELL, 1, PLAIN),
            (B, BUY, 1, REDUCE_ONLY),
            (C, SELL, 1, PLAIN),
            (B, BUY, 1, REDUCE_ONLY),
            (D, BUY, 1, PLAIN),
            (E, SELL, 1, REDUCE_ONLY),
            (A, SELL, 2, PLAIN),
            (D, BUY, 2, REDUCE_ONLY),
            (E, SELL, 1, PLAIN),
        ),
        1,
    ),
    "twelve market orders on one symbol": (
        _alone(
            (C, SELL, 1, REDUCE_ONLY),
            (A, BUY, 1, PLAIN),
            (C, SELL, 1, REDUCE_ONLY),
            (A, SELL, 2, PLAIN),
            (B, BUY, 2, REDUCE_ONLY),
            (B, BUY, 2, PLAIN),
            (E, SELL, 1, REDUCE_ONLY),
            (A, SELL, 1, REDUCE_ONLY),
            (D, BUY, 1, PLAIN),
            (A, SELL, 1, REDUCE_ONLY),
            (D, BUY, 2, PLAIN),
            (B, SELL, 1, PLAIN),
            (C, SELL, 1, PLAIN),
            (E, SELL, 1, PLAIN),
        ),
        1,
    ),
    "fifteen market orders on one symbol": (
        _alone(
            (C, SELL, 1, REDUCE_ONLY),
            (A, BUY, 1, PLAIN),
            (C, SELL, 1, REDUCE_ONLY),
            (A, SELL, 2, PLAIN),
            (B, BUY, 2, REDUCE_ONLY),
            (B, BUY, 2, PLAIN),
            (E, SELL, 1, REDUCE_ONLY),
            (A, SELL, 1, REDUCE_ONLY),
            (C, BUY, 1, PLAIN),
            (A, SELL, 1, REDUCE_ONLY),
            (D, SELL, 3, PLAIN),
            (D, BUY, 2, REDUCE_ONLY),
            (B, SELL, 1, PLAIN),
            (C, SELL, 1, PLAIN),
            (D, BUY, 1, PLAIN),
            (E, BUY, 2, PLAIN),
            (E, SELL, 1, PLAIN),
        ),
        0,
    ),
    "fifteen market orders on one symbol, the position gone": (
        _alone(
            (C, SELL, 1, REDUCE_ONLY),
            (A, BUY, 1, PLAIN),
            (A, SELL, 2, PLAIN),
            (B, SELL, 1, PLAIN),
            (C, SELL, 1, PLAIN),
            (B, BUY, 2, PLAIN),
            (C, BUY, 1, PLAIN),
            (D, BUY, 1, PLAIN),
            (D, SELL, 3, PLAIN),
            (E, BUY, 2, PLAIN),
            (E, SELL, 1, PLAIN),
        ),
        0,
    ),
    "a trigger exit beside a batch of entries, weighed whole": (
        _alone(
            (B, SELL, 1, PLAIN),
            (C, SELL, 2, REDUCE_ONLY),
            (B, SELL, 2, REDUCE_ONLY),
            (C, SELL, 1, PLAIN),
            (D, BUY, 1, REDUCE_ONLY),
            (C, BUY, 2, PLAIN),
        ),
        0,
    ),
    "nine chained exits beside two resting exits": (
        _alone(
            (A, BUY, 1, REDUCE_ONLY),
            (E, SELL, 1, PLAIN),
            (A, BUY, 1, REDUCE_ONLY),
            (B, BUY, 1, PLAIN),
            (E, SELL, 1, REDUCE_ONLY),
        ),
        1,
    ),
    "nine orders whose completions pass the states weighed": (
        _alone(
            (A, SELL, 3, PLAIN),
            (B, BUY, 3, REDUCE_ONLY),
            (B, BUY, 3, PLAIN),
            (A, SELL, 3, REDUCE_ONLY),
            (C, SELL, 3, PLAIN),
            (D, BUY, 2, REDUCE_ONLY),
            (E, BUY, 3, PLAIN),
            (C, SELL, 2, REDUCE_ONLY),
            (E, SELL, 3, PLAIN),
        ),
        0,
    ),
    "a capped exit given room beside entries on another symbol": (
        _alone(
            (D, BUY, 1, PLAIN),
            (C, SELL, 1, REDUCE_ONLY),
            (A, SELL, 1, PLAIN),
            *((E, BUY, 1, PLAIN),) * (PADDING // 2),
            *((E, SELL, 1, PLAIN),) * (PADDING // 2),
        ),
        1,
    ),
    "a capped exit given room beside entries of both sides": (
        _alone(
            (D, BUY, 1, PLAIN),
            (C, SELL, 1, REDUCE_ONLY),
            (E, BUY, 1, PLAIN),
            (A, SELL, 1, REDUCE_ONLY),
            *((E, BUY, 1, PLAIN),) * (PADDING // 2 - 1),
            *((E, SELL, 1, PLAIN),) * (PADDING // 2),
        ),
        0,
    ),
    "a capped exit given room beside a trigger and entries on another symbol": (
        _alone(
            (D, BUY, 1, PLAIN),
            (C, SELL, 1, REDUCE_ONLY),
            (A, SELL, 1, PLAIN),
            (B, BUY, 1, REDUCE_ONLY),
            *((E, BUY, 1, PLAIN),) * (TRIGGER_PADDING // 2),
            *((E, SELL, 1, PLAIN),) * (TRIGGER_PADDING // 2),
        ),
        1,
    ),
    "a capped exit given room beside sells": (
        _alone(
            (D, BUY, 1, PLAIN),
            (C, SELL, 1, REDUCE_ONLY),
            (A, SELL, 1, PLAIN),
            *((E, SELL, 1, PLAIN),) * PADDING,
        ),
        1,
    ),
}


def _each_runner() -> list[ParameterSet]:
    return [
        pytest.param(
            {**PAST_THE_BOUND, **IN_ONLY_ITS_OWN_LISTING}[name],
            calls,
            reads + _later_cycle_reads(name, runner),
            run,
            id=f"{name}, {runner}",
        )
        for (name, (calls, reads)), (runner, run) in product(
            CALLS.items(), RUNNERS.items()
        )
    ]


def _later_cycle_reads(name: str, runner: str) -> int:
    return READS_OF_THE_LATER_CANDLE.get(name, 0) if runner == BACKTEST else 0


def _listings(scenario: Scenario) -> list[Scenario]:
    bookings = scenario.bookings
    rotated = [bookings[turn:] + bookings[:turn] for turn in range(1, len(bookings))]
    deciding = [
        listed + bookings[DECIDING:]
        for listed in permutations(bookings[:DECIDING])
        if listed != bookings[:DECIDING]
    ]
    return [
        replace(scenario, bookings=listed)
        for listed in (*rotated, bookings[::-1], *deciding)
    ]


def _each_listing() -> list[ParameterSet]:
    return list(chain.from_iterable(map(_listed, PAST_THE_BOUND.items())))


def _listed(named: tuple[str, Scenario]) -> list[ParameterSet]:
    name, scenario = named
    return [
        pytest.param(scenario, listed, run, id=f"{name}, listing {at}, {runner}")
        for (at, listed), (runner, run) in product(
            enumerate(_listings(scenario)), RUNNERS.items()
        )
    ]


@pytest.mark.parametrize(("scenario", "calls", "reads", "run"), _each_runner())
async def test_the_calls_and_reads_of_a_lane_past_the_search_bound(
    scenario, calls, reads, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert calls_of(outcome) == calls
    assert outcome.position_reads == reads
    assert_scenario_delivered(scenario, outcome)


@pytest.mark.parametrize(("scenario", "listed", "run"), _each_listing())
async def test_a_lane_past_the_search_bound_ends_alike_in_every_listing(
    scenario, listed, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    await assert_listing_ends_alike(scenario, listed, outcome, run)
