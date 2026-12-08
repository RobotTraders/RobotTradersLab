import logging
from dataclasses import replace
from functools import partial

import pytest
from venue_double_helpers import (
    BTC,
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
    assert_listing_ends_alike,
    assert_listing_independent,
    assert_scenario_delivered,
)
from venue_scenario_helpers import (
    PLAIN,
    REDUCE_ONLY,
    STEPS_PER_UNIT,
    A,
    B,
    Batch,
    C,
    Cancel,
    D,
    E,
    EndState,
    Outcome,
    RestingOrder,
    Scenario,
    calls_of,
    closes,
    closes_position,
    exits,
    market_entry,
    resting_entry,
    resting_exit,
    run_in_backtest,
    run_in_live_cycles,
)

from robottraderslab import Symbol
from robottraderslab.strategies import PositionSide
from robottraderslab_core.exchanges import OrderSide

MARKET = OrderKind.MARKET
LIMIT = OrderKind.LIMIT
TRIGGER = OrderKind.TRIGGER
STOP_PRICE = 95.0
HALF = 0.5
FAR_BELOW_PRICE = 50.0
LONG = PositionSide.LONG
MINIMUM_ORDER_VALUE = 200.0
CANCEL = OrderKind.CANCEL
CUT = "is cut by"
FULLY_COMMITTED = "fully committed"
A_ENTRY = "a entry"
B_ENTRY = "b entry"
D_EXIT = "d exit"
C_AND_E = "c and e exits"
C_ENTRY = "c entry"
E_ENTRY = "e entry"
A_CLOSE = "a close"
FIRST_BATCH = "first batch"
SKIPPED = "skipped after"
TWIN_EXITS_BEFORE_THE_ENTRY_AWAITING_ONE = [
    [(B, BUY, 1, PLAIN)],
    [(D, SELL, 1, PLAIN)],
    [(D, SELL, 1, PLAIN)],
    [(A, BUY, 1, PLAIN)],
    [(E, BUY, 1, REDUCE_ONLY)],
]


def _in_one_batch(scenario: Scenario) -> Scenario:
    return replace(scenario, bookings=(Batch(orders=scenario.bookings),))


T5 = Scenario(
    held={A: 1, C: 2},
    bookings=(market_entry(B, SELL, 1), closes(A), closes(C)),
)
T5_IN_ONE_BATCH = Scenario(
    held={A: 1, C: 2},
    bookings=(Batch(orders=(market_entry(B, SELL, 1), closes(A), closes(C))),),
)
T5_WITHOUT_FREE_MARGIN = Scenario(
    held={A: 1, C: 2},
    bookings=(market_entry(B, SELL, 1), closes(A), closes(C)),
    venue=VenueOptions(no_free_margin=True),
)
EXITS_OF_TWO_SYMBOLS_IN_ONE_BATCH = Scenario(
    held={A: 1},
    eth_held={A: 1},
    bookings=(Batch(orders=(exits(A, 1), exits(A, 1, symbol=ETH))),),
)
TWO_EXITS_IN_ONE_BATCH = Scenario(
    held={A: 1, B: 1, C: 1},
    bookings=(Batch(orders=(exits(A, 1), exits(C, 1))),),
)
TWO_EXITS_IN_ONE_BATCH_BESIDE_A_RESTING_TAKE_PROFIT = Scenario(
    held={A: 1, B: 1, C: 1},
    resting_exits={B: 1},
    bookings=(Batch(orders=(exits(A, 1), exits(C, 1))),),
)
EXIT_AND_AN_ENTRY_GIVING_IT_ROOM_IN_ONE_BATCH = Scenario(
    held={A: 2, B: -1},
    bookings=(Batch(orders=(exits(A, 2), market_entry(C, BUY, 1))),),
)
EXIT_THEN_ITS_CANCEL = Scenario(
    held={A: 3},
    resting={A: 1},
    bookings=(exits(A, 1), Cancel(tag=A)),
    end=EndState(shares={A: 2}, venue=2),
)
CANCEL_THEN_ITS_EXIT = Scenario(
    held={A: 3},
    resting={A: 1},
    bookings=(Cancel(tag=A), exits(A, 1)),
    end=EndState(shares={A: 2}, venue=2),
)
EXIT_WITH_A_PLAIN_PART = Scenario(
    held={A: 3, B: -1},
    bookings=(closes(A),),
)
TWO_PLAIN_PARTS_OF_ONE_SYMBOL = Scenario(
    held={A: 1, C: 1, B: -2},
    bookings=(closes(A), closes(C), closes(B)),
    end=EndState(shares={A: 0, B: 0, C: 0}, venue=0),
)
OPPOSITE_EXITS_WITHOUT_FREE_MARGIN = Scenario(
    held={A: 1, B: -1},
    bookings=(closes(A), closes(B)),
    venue=VenueOptions(no_free_margin=True),
)
EXITS_OF_A_POSITION_TAKEN_OFF = Scenario(
    held={A: -1, B: -1},
    bookings=(closes(A), closes(B)),
    venue=VenueOptions(position_gone_before_first_order=True),
)

TAKE_PROFIT_IN_A_BATCH_LED_BY_A_PLAIN_EXIT_OF_ANOTHER_SYMBOL = Scenario(
    held={A: 2},
    eth_held={A: 1, B: -1},
    bookings=(Batch(orders=(exits(B, 1, symbol=ETH), resting_exit(A, LONG, 2))),),
)
TWO_TAKE_PROFITS_IN_ONE_BATCH_ABOVE_THE_POSITION = Scenario(
    held={A: 3, C: 2},
    bookings=(Batch(orders=(resting_exit(A, LONG, 3), resting_exit(C, LONG, 3))),),
)
TWO_TAKE_PROFITS_SHARING_A_POSITION_SHORT_OF_BOTH = Scenario(
    held={A: 1, C: 1, B: -1},
    bookings=(resting_exit(C, LONG, 1), resting_exit(A, LONG, 1)),
)
PLAIN_TAKE_PROFIT_UNDER_THE_MINIMUM_ORDER_VALUE = Scenario(
    held={A: 1, B: -1},
    bookings=(resting_exit(A, LONG, 1, reduce_only=PLAIN),),
    minimum_order_value=MINIMUM_ORDER_VALUE,
)
TAKE_PROFIT_THEN_AN_EXIT = Scenario(
    held={A: 1},
    bookings=(resting_exit(A, LONG, 1), exits(A, 1)),
)
TAKE_PROFIT_IN_A_BATCH_THEN_AN_EXIT = Scenario(
    held={A: 1},
    bookings=(Batch(orders=(resting_exit(A, LONG, 1),)), exits(A, 1)),
)

TWO_TAKE_PROFITS_EACH_BEFORE_ITS_PROFILES_ENTRY = Scenario(
    held={A: 1, B: 1},
    bookings=(
        resting_exit(A, LONG, 1),
        market_entry(A, SELL, 2),
        resting_exit(B, LONG, 1),
        market_entry(B, SELL, 2),
    ),
)
TWO_TAKE_PROFITS_LISTED_AGAIN = replace(
    TWO_TAKE_PROFITS_EACH_BEFORE_ITS_PROFILES_ENTRY,
    bookings=(
        resting_exit(B, LONG, 1),
        market_entry(B, SELL, 2),
        resting_exit(A, LONG, 1),
        market_entry(A, SELL, 2),
    ),
)

CAPPED_EXIT_BOOKED_APART_FROM_A_BATCH_OF_AN_UNCAPPED_CLOSE = Scenario(
    held={A: 1, B: 2, C: -1},
    bookings=(
        exits(C, 1),
        Batch(orders=(exits(B, 1, reduce_only=REDUCE_ONLY), closes(A))),
        exits(B, 1, reduce_only=REDUCE_ONLY),
    ),
    venue=VenueOptions(no_free_margin=True),
)
CAPPED_EXIT_BOOKED_APART_WITH_FREE_MARGIN = Scenario(
    held={A: 1, B: 2, C: -1},
    bookings=(
        Batch(orders=(exits(B, 1, reduce_only=REDUCE_ONLY), closes(A))),
        exits(B, 1, reduce_only=REDUCE_ONLY),
    ),
)

IDENTICAL_ENTRIES_ONE_AWAITED_BY_AN_EXIT = Scenario(
    held={A: -2, C: 1},
    bookings=(
        market_entry(B, BUY, 2, "booking 1"),
        exits(A, 2, reduce_only=REDUCE_ONLY, after=("booking 1",)),
        exits(C, 1, reduce_only=REDUCE_ONLY),
        market_entry(B, BUY, 2),
    ),
    venue=VenueOptions(answers={B: FillsPart(quantity=0.5)}),
    end=EndState(shares={A: -1.5, B: 1, C: 0.5}, venue=0),
)
IDENTICAL_ENTRIES_ONE_AWAITED_BY_AN_EXIT_LISTED_AGAIN = replace(
    IDENTICAL_ENTRIES_ONE_AWAITED_BY_AN_EXIT,
    bookings=(
        exits(C, 1, reduce_only=REDUCE_ONLY),
        market_entry(B, BUY, 2),
        market_entry(B, BUY, 2, "booking 1"),
        exits(A, 2, reduce_only=REDUCE_ONLY, after=("booking 1",)),
    ),
)

PLAIN_TAKE_PROFIT_BEHIND_AN_ENTRY_WHOSE_FILL_IS_UNREAD = Scenario(
    held={},
    bookings=(
        market_entry(B, BUY, 2),
        resting_exit(B, LONG, 2, reduce_only=PLAIN),
    ),
    venue=VenueOptions(answers={B: Answer.READS_NO_FILL}),
)

TWO_EXITS_IN_ONE_BATCH_ON_AN_ACCOUNT_LISTING_NO_OPEN_ORDERS = replace(
    TWO_EXITS_IN_ONE_BATCH, open_orders_declared=False
)
STOP_BESIDE_TAKE_PROFITS_COVERING_THE_POSITION = Scenario(
    held={A: 1, B: 1},
    resting_exits={A: 1, B: 1},
    bookings=(resting_exit(B, LONG, 1, kind=TRIGGER, price=STOP_PRICE),),
)
AN_ENTRY_GIVING_ROOM_AND_AN_ENTRY_AN_EXIT_WAITS_ON = Scenario(
    held={A: 1},
    bookings=(
        market_entry(B, SELL, 1, "w"),
        exits(A, 1, after=("w",)),
        market_entry(C, BUY, 1),
    ),
)
A_PLAIN_PART_AND_AN_ENTRY_AN_EXIT_WAITS_ON = Scenario(
    held={A: 2, B: 1, C: -2},
    bookings=(
        exits(A, 2),
        market_entry(C, SELL, 1, "w"),
        exits(B, 1, after=("w",)),
    ),
)
A_PLAIN_PART_AND_AN_ENTRY_TAKING_ROOM = Scenario(
    held={A: 2, C: -1},
    bookings=(exits(A, 2), market_entry(B, SELL, 1)),
)
A_CAPPED_EXIT_AND_THE_ENTRY_GIVING_IT_ROOM = Scenario(
    held={A: 2, B: -1},
    bookings=(exits(A, 2, reduce_only=REDUCE_ONLY), market_entry(C, BUY, 1)),
)
A_REDUCING_PIECE_AND_AN_ENTRY_AN_EXIT_WAITS_ON = Scenario(
    held={A: 1, C: 1},
    bookings=(
        market_entry(B, SELL, 1, "w"),
        exits(A, 1, after=("w",)),
        exits(C, 1),
    ),
)
A_BATCH_OF_AN_EXIT_AND_AN_ENTRY_TAKING_ITS_ROOM = Scenario(
    held={A: 2, C: -1},
    bookings=(Batch(orders=(exits(A, 2), market_entry(B, SELL, 1))),),
)

A_CAPPED_EXIT_AND_AN_UNCAPPED_ONE_SHARING_A_SIDE = Scenario(
    held={A: 1, B: 1, C: -1},
    bookings=(exits(A, 1), exits(B, 1, reduce_only=REDUCE_ONLY)),
)

A_BATCH_BESIDE_A_CAPPED_EXIT_THE_POSITION_COVERS = Scenario(
    held={A: 1, B: 1, C: 1},
    bookings=(
        Batch(orders=(exits(A, 1, reduce_only=REDUCE_ONLY), exits(C, 1))),
        exits(B, 1, reduce_only=REDUCE_ONLY),
    ),
)

A_BATCH_BESIDE_A_CAPPED_EXIT_ON_UNREAD_POSITIONS = Scenario(
    held={A: 1, B: 1, C: 1},
    bookings=(
        Batch(orders=(exits(A, 1, reduce_only=REDUCE_ONLY), exits(C, 1))),
        exits(B, 1, reduce_only=REDUCE_ONLY),
    ),
    positions_declared=False,
    venue=VenueOptions(positions_unreadable=True),
)

A_BATCH_BESIDE_A_CAPPED_EXIT_OF_THE_OTHER_SIDE_ON_UNREAD_POSITIONS = Scenario(
    held={A: 1, B: -1, C: 1},
    bookings=(
        Batch(
            orders=(
                exits(A, 1, reduce_only=REDUCE_ONLY),
                exits(C, 1, reduce_only=REDUCE_ONLY),
            )
        ),
        exits(B, 1, reduce_only=REDUCE_ONLY),
    ),
    positions_declared=False,
)

TWO_EXITS_OF_ONE_PROFILE_ON_ONE_SYMBOL = Scenario(
    held={A: 3},
    bookings=(exits(A, 2), exits(A, 1)),
)

ONE_PROFILES_EXITS_OF_TWO_SIDES_ON_TWO_SYMBOLS = Scenario(
    held={A: 1},
    eth_held={A: -1},
    bookings=(
        exits(A, 1, reduce_only=REDUCE_ONLY),
        exits(A, 1, reduce_only=REDUCE_ONLY, symbol=ETH),
    ),
)

ONE_PROFILES_EXITS_OF_ONE_SIDE_ON_TWO_SYMBOLS = Scenario(
    held={A: 1},
    eth_held={A: 1},
    bookings=(
        exits(A, 1, reduce_only=REDUCE_ONLY),
        exits(A, 1, reduce_only=REDUCE_ONLY, symbol=ETH),
    ),
)

A_BATCH_BESIDE_AN_UNCAPPED_EXIT_THE_POSITION_COVERS = Scenario(
    held={A: 1, B: 1, C: 1},
    bookings=(Batch(orders=(exits(A, 1), exits(C, 1))), exits(B, 1)),
)

EXIT_BEHIND_A_CLOSE_OF_A_SHARE_BEHIND_AN_ENTRY_OF_UNREAD_FILL = Scenario(
    held={A: 1, C: 2},
    bookings=(
        market_entry(B, SELL, 2),
        resting_entry(C, 1),
        closes_position(C, HALF),
        exits(A, 1),
    ),
    end=EndState(
        shares={B: -2, C: 1.5},
        venue=-HALF,
        resting=(RestingOrder(C, BUY, 1, reduce_only=PLAIN, price=FAR_BELOW_PRICE),),
    ),
    sends={
        A: ((SELL, HALF, REDUCE_ONLY, MARKET), (SELL, HALF, PLAIN, MARKET)),
        B: ((SELL, 2, PLAIN, MARKET),),
        C: ((BUY, 1, PLAIN, LIMIT), (SELL, HALF, REDUCE_ONLY, MARKET)),
    },
    venue=VenueOptions(answers={B: Answer.READS_NO_FILL}),
)

FLAT_NET = Scenario(
    held={A: 1, B: -1},
    bookings=(
        exits(A, 1),
        exits(B, 1, reduce_only=REDUCE_ONLY),
        market_entry(C, BUY, 2),
    ),
    end=EndState(shares={C: 2}, venue=2),
)
FLAT_NET_MIRRORED = Scenario(
    held={A: -1, B: 1},
    bookings=(
        exits(A, 1),
        exits(B, 1, reduce_only=REDUCE_ONLY),
        market_entry(C, SELL, 2),
    ),
    end=EndState(shares={C: -2}, venue=-2),
)
FLAT_NET_OF_FOUR_PROFILES = Scenario(
    held={A: 1, D: 1, B: -2},
    bookings=(
        exits(A, 1),
        exits(D, 1),
        exits(B, 2, reduce_only=REDUCE_ONLY),
        market_entry(C, BUY, 3),
    ),
    end=EndState(shares={C: 3}, venue=3),
)
FLAT_NET_OF_FIVE_PROFILES = Scenario(
    held={A: 1, D: 1, B: -1, E: -1},
    bookings=(
        exits(A, 1),
        exits(D, 1),
        exits(B, 1, reduce_only=REDUCE_ONLY),
        exits(E, 1, reduce_only=REDUCE_ONLY),
        market_entry(C, BUY, 3),
    ),
    end=EndState(shares={C: 3}, venue=3),
)
FLAT_NET_OF_TEN_ORDERS = Scenario(
    held={A: 2, D: 2, B: -2, E: -2},
    bookings=(
        exits(A, 1),
        exits(A, 1),
        exits(D, 1),
        exits(D, 1),
        exits(B, 1, reduce_only=REDUCE_ONLY),
        exits(B, 1, reduce_only=REDUCE_ONLY),
        exits(E, 1, reduce_only=REDUCE_ONLY),
        exits(E, 1, reduce_only=REDUCE_ONLY),
        market_entry(C, BUY, 3),
        market_entry(C, BUY, 3),
    ),
    end=EndState(shares={C: 6}, venue=6),
)
FLAT_NET_OF_TWELVE_ORDERS = replace(
    FLAT_NET_OF_TEN_ORDERS,
    bookings=(
        *FLAT_NET_OF_TEN_ORDERS.bookings[:8],
        market_entry(C, BUY, 2),
        market_entry(C, BUY, 2),
        market_entry(C, BUY, 2),
        market_entry(C, BUY, 2),
    ),
    end=EndState(shares={C: 8}, venue=8),
)
FLAT_NET_WHOSE_CAPPED_EXIT_SORTS_FIRST = Scenario(
    held={A: -1, B: 1},
    bookings=(
        exits(B, 1),
        exits(A, 1, reduce_only=REDUCE_ONLY),
        market_entry(C, BUY, 2),
    ),
    end=EndState(shares={C: 2}, venue=2),
)
FLAT_NET_WHOSE_CAPPED_EXIT_SORTS_LAST = Scenario(
    held={A: 1, C: -1},
    bookings=(
        exits(A, 1),
        exits(C, 1, reduce_only=REDUCE_ONLY),
        market_entry(B, BUY, 2),
    ),
    end=EndState(shares={B: 2}, venue=2),
)
FLAT_NET_BESIDE_A_TAKE_PROFIT_OF_THE_ENTRY = Scenario(
    held={A: 1, B: -1},
    bookings=(
        exits(A, 1),
        exits(B, 1, reduce_only=REDUCE_ONLY),
        market_entry(C, BUY, 2),
        resting_exit(C, LONG, 2),
    ),
    end=EndState(
        shares={C: 2},
        venue=2,
        resting=(RestingOrder(C, SELL, 2),),
    ),
)
PLAIN_EXIT_TAKING_THE_ROOM_OF_A_CAPPED_EXIT = Scenario(
    held={A: -1, B: 1, C: 1, D: -1},
    bookings=(exits(A, 1), exits(B, 1), exits(D, 1, reduce_only=REDUCE_ONLY)),
    end=EndState(shares={C: 1}, venue=1),
)
ENTRY_SHORT_OF_GIVING_ROOM_WHOSE_FILL_IS_UNREAD = Scenario(
    held={A: -2, B: 1, C: -3},
    bookings=(market_entry(D, BUY, 2), exits(B, 1)),
    venue=VenueOptions(answers={D: Answer.READS_NO_FILL}),
    end=EndState(shares={A: -2, C: -3, D: 2}, venue=-3),
)
CLOSE_BEHIND_AN_ENTRY_OF_UNREAD_FILL = Scenario(
    held={B: 3, C: -3},
    bookings=(market_entry(C, BUY, 3), closes(B)),
    venue=VenueOptions(answers={C: Answer.READS_NO_FILL}),
    end=EndState(shares={}, venue=0),
)
CLOSE_BEHIND_AN_ENTRY_OF_UNREAD_FILL_MIRRORED = Scenario(
    held={B: -3, C: 3},
    bookings=(market_entry(C, SELL, 3), closes(B)),
    venue=VenueOptions(answers={C: Answer.READS_NO_FILL}),
    end=EndState(shares={}, venue=0),
)
CLOSES_OF_FIVE_PROFILES_BEHIND_AN_ENTRY_OF_UNREAD_FILL = Scenario(
    held={A: 1, B: 2, C: -2, E: -1},
    bookings=(market_entry(D, BUY, 3), closes(A), closes(B)),
    venue=VenueOptions(answers={D: Answer.READS_NO_FILL}),
    end=EndState(shares={C: -2, D: 3, E: -1}, venue=0),
)
BATCH_BESIDE_AN_EARLIER_TAG_BEHIND_AN_ENTRY_OF_UNREAD_FILL = Scenario(
    held={A: 1, B: 1, C: 1, D: -3},
    bookings=(
        market_entry(E, BUY, 3),
        Batch(orders=(closes(A), closes(C))),
        closes(B),
    ),
    venue=VenueOptions(answers={E: Answer.READS_NO_FILL}),
    end=EndState(shares={D: -3, E: 3}, venue=0),
)
BATCH_BESIDE_AN_EARLIER_TAG_WAITING_ON_IT = Scenario(
    held={B: 1, C: 1, D: -1, E: 1},
    bookings=(
        Batch(
            orders=(exits(C, 1, reduce_only=REDUCE_ONLY), exits(E, 1)), label=C_AND_E
        ),
        exits(B, 1, after=(C_AND_E,)),
    ),
    end=EndState(shares={D: -1}, venue=-1),
)
CLOSE_BESIDE_AN_ENTRY_GIVING_IT_PART_OF_ITS_ROOM = Scenario(
    held={A: 3, D: -2},
    bookings=(market_entry(B, SELL, 2), closes(D)),
    venue=VenueOptions(answers={B: Answer.READS_NO_FILL}),
    end=EndState(shares={A: 3, B: -2}, venue=1),
)
CLOSE_BESIDE_AN_ENTRY_GIVING_IT_PART_OF_ITS_ROOM_MIRRORED = Scenario(
    held={A: -3, D: 2},
    bookings=(market_entry(B, BUY, 2), closes(D)),
    venue=VenueOptions(answers={B: Answer.READS_NO_FILL}),
    end=EndState(shares={A: -3, B: 2}, venue=-1),
)
CLOSE_BESIDE_AN_ENTRY_OF_READ_FILL_GIVING_IT_PART_OF_ITS_ROOM = replace(
    CLOSE_BESIDE_AN_ENTRY_GIVING_IT_PART_OF_ITS_ROOM, venue=VenueOptions()
)
CLOSE_BESIDE_AN_ENTRY_GIVING_IT_ALL_ITS_ROOM = Scenario(
    held={A: 3, D: -2},
    bookings=(market_entry(B, SELL, 3), closes(D)),
    venue=VenueOptions(answers={B: Answer.READS_NO_FILL}),
    end=EndState(shares={A: 3, B: -3}, venue=0),
)
CLOSES_OF_FOUR_PROFILES_BESIDE_AN_ENTRY_GIVING_PART_OF_THEIR_ROOM = Scenario(
    held={A: 3, D: -1, E: -1},
    bookings=(market_entry(B, SELL, 2), closes(D), closes(E)),
    venue=VenueOptions(answers={B: Answer.READS_NO_FILL}),
    end=EndState(shares={A: 3, B: -2}, venue=1),
)
CLOSES_OF_FIVE_PROFILES_BESIDE_AN_ENTRY_GIVING_PART_OF_THEIR_ROOM = Scenario(
    held={A: 2, C: 2, D: -1, E: -2},
    bookings=(market_entry(B, SELL, 2), closes(D), closes(E)),
    venue=VenueOptions(answers={B: Answer.READS_NO_FILL}),
    end=EndState(shares={A: 2, B: -2, C: 2}, venue=2),
)
EXIT_OVER_AN_ENTRY_OF_UNREAD_FILL = Scenario(
    held={B: 3, C: -3},
    bookings=(market_entry(C, BUY, 1, label=C_ENTRY), closes(B, after=(C_ENTRY,))),
    venue=VenueOptions(answers={C: Answer.READS_NO_FILL}),
    end=EndState(shares={C: -2}, venue=-2),
)
EXIT_OVER_AN_ENTRY_OF_UNREAD_FILL_ON_AN_UNREADABLE_POSITION = replace(
    EXIT_OVER_AN_ENTRY_OF_UNREAD_FILL,
    venue=VenueOptions(answers={C: Answer.READS_NO_FILL}, positions_unreadable=True),
    end=EndState(shares={B: 3, C: -2}, venue=1),
)
PLAIN_CLOSE_BEHIND_AN_AWAITED_ENTRY_OF_UNREAD_FILL = Scenario(
    held={B: -3, D: 2},
    bookings=(
        market_entry(A, BUY, 1, label=A_ENTRY),
        closes(B, after=(A_ENTRY,)),
        exits(D, 1),
    ),
    venue=VenueOptions(answers={A: Answer.READS_NO_FILL}),
    end=EndState(shares={A: 1, D: 1}, venue=2),
)
PLAIN_CLOSE_BEHIND_AN_AWAITED_ENTRY_OF_UNREAD_FILL_MIRRORED = Scenario(
    held={B: 3, D: -2},
    bookings=(
        market_entry(A, SELL, 1, label=A_ENTRY),
        closes(B, after=(A_ENTRY,)),
        exits(D, 1),
    ),
    venue=VenueOptions(answers={A: Answer.READS_NO_FILL}),
    end=EndState(shares={A: -1, D: -1}, venue=-2),
)
CLOSE_BESIDE_AN_ENTRY_OF_UNREAD_FILL_GIVING_A_CAPPED_EXIT_ROOM = Scenario(
    held={A: -1, D: 1, E: -2},
    bookings=(
        Batch(orders=(exits(D, 1, reduce_only=REDUCE_ONLY), closes(A))),
        Batch(orders=(closes(E), market_entry(C, BUY, 3))),
    ),
    venue=VenueOptions(answers={C: Answer.READS_NO_FILL}),
    end=EndState(shares={C: 3}, venue=3),
)
EXITS_OF_A_BATCH_BEHIND_A_BATCH_OF_UNREAD_FILL = Scenario(
    held={A: 2, B: -2, D: -3, E: 2},
    bookings=(
        Batch(
            orders=(
                exits(B, 2),
                market_entry(C, SELL, 1),
                exits(A, 1, reduce_only=REDUCE_ONLY),
            ),
            after=(),
            label=FIRST_BATCH,
        ),
        Batch(orders=(exits(E, 2), market_entry(D, SELL, 1)), after=(FIRST_BATCH,)),
    ),
    venue=VenueOptions(answers={C: Answer.READS_NO_FILL, D: Answer.READS_NO_FILL}),
    end=EndState(shares={A: 1, C: -1, D: -4}, venue=-4),
)
PLAIN_EXITS_BESIDE_ENTRIES_OF_UNREAD_FILL = Scenario(
    held={C: 3, D: -3, E: 2},
    bookings=(
        market_entry(E, BUY, 1),
        exits(D, 1),
        market_entry(E, SELL, 1, after=()),
        exits(D, 1),
        exits(D, 1, reduce_only=REDUCE_ONLY, after=()),
    ),
    venue=VenueOptions(answers={E: Answer.READS_NO_FILL}),
    end=EndState(shares={C: 3, D: -1, E: 2}, venue=4),
)
CLOSE_READ_AGAIN_AFTER_AN_ENTRY_OF_UNREAD_FILL = Scenario(
    held={A: 1, D: -2},
    bookings=(
        closes(A, label=A_CLOSE),
        market_entry(E, BUY, 3, after=(A_CLOSE,), label=E_ENTRY),
        closes(D, after=(E_ENTRY,)),
    ),
    venue=VenueOptions(answers={E: Answer.READS_NO_FILL}),
    end=EndState(shares={E: 3}, venue=3),
)
EXIT_OVER_AN_ENTRY_FILLED_IN_PART_UNREAD = replace(
    EXIT_OVER_AN_ENTRY_OF_UNREAD_FILL,
    bookings=(market_entry(C, BUY, 2, label=C_ENTRY), closes(B, after=(C_ENTRY,))),
    venue=VenueOptions(answers={C: FillsPart(1.0, readable=False)}),
    end=EndState(shares={C: -2}, venue=-2),
)
CLOSES_OF_FIVE_PROFILES_BEHIND_AN_AWAITED_ENTRY_OF_UNREAD_FILL = Scenario(
    held={A: 2, C: 1, D: 2, E: -2},
    bookings=(
        market_entry(B, SELL, 3, label=B_ENTRY),
        closes(A, after=(B_ENTRY,)),
        closes(D, after=(B_ENTRY,)),
    ),
    venue=VenueOptions(answers={B: Answer.READS_NO_FILL}),
    end=EndState(shares={B: -3, C: 1, E: -2}, venue=-4),
)
TWIN_PLAIN_EXITS_ONE_AWAITED_BY_AN_ENTRY = Scenario(
    held={C: -2, D: 2, E: -1},
    bookings=(
        market_entry(B, BUY, 1, label=B_ENTRY),
        exits(D, 1, after=(B_ENTRY,), label=D_EXIT),
        market_entry(A, BUY, 1, after=(D_EXIT,), label=A_ENTRY),
        exits(D, 1),
        closes(E, after=(A_ENTRY,)),
    ),
)
TWIN_PLAIN_EXITS_ONE_AWAITED_BY_AN_ENTRY_LISTED_AGAIN = replace(
    TWIN_PLAIN_EXITS_ONE_AWAITED_BY_AN_ENTRY,
    bookings=(
        exits(D, 1),
        market_entry(B, BUY, 1, label=B_ENTRY),
        exits(D, 1, after=(B_ENTRY,), label=D_EXIT),
        market_entry(A, BUY, 1, after=(D_EXIT,), label=A_ENTRY),
        closes(E, after=(A_ENTRY,)),
    ),
)
FLAT_NET_IN_ONE_BATCH = _in_one_batch(FLAT_NET)
CLOSE_BEHIND_AN_ENTRY_OF_UNREAD_FILL_IN_ONE_BATCH = _in_one_batch(
    CLOSE_BEHIND_AN_ENTRY_OF_UNREAD_FILL
)
CLOSE_BESIDE_AN_ENTRY_GIVING_IT_PART_OF_ITS_ROOM_IN_ONE_BATCH = _in_one_batch(
    CLOSE_BESIDE_AN_ENTRY_GIVING_IT_PART_OF_ITS_ROOM
)
PLAIN_BEFORE_PARTIAL_ROOM = [
    pytest.param(CLOSE_BESIDE_AN_ENTRY_GIVING_IT_PART_OF_ITS_ROOM, id="a close"),
    pytest.param(
        CLOSE_BESIDE_AN_ENTRY_GIVING_IT_PART_OF_ITS_ROOM_MIRRORED,
        id="a close, mirrored",
    ),
    pytest.param(
        CLOSE_BESIDE_AN_ENTRY_OF_READ_FILL_GIVING_IT_PART_OF_ITS_ROOM,
        id="a close beside an entry of read fill",
    ),
    pytest.param(
        CLOSE_BESIDE_AN_ENTRY_GIVING_IT_PART_OF_ITS_ROOM_IN_ONE_BATCH,
        id="a close in one batch",
    ),
    pytest.param(
        CLOSES_OF_FOUR_PROFILES_BESIDE_AN_ENTRY_GIVING_PART_OF_THEIR_ROOM,
        id="closes of four profiles",
    ),
    pytest.param(
        CLOSES_OF_FIVE_PROFILES_BESIDE_AN_ENTRY_GIVING_PART_OF_THEIR_ROOM,
        id="closes of five profiles",
    ),
    pytest.param(
        CLOSE_BESIDE_AN_ENTRY_GIVING_IT_ALL_ITS_ROOM,
        id="a close beside an entry giving it all its room",
    ),
]
RANGE_RESOLVED_BY_THE_READ = [
    pytest.param(
        PLAIN_CLOSE_BEHIND_AN_AWAITED_ENTRY_OF_UNREAD_FILL,
        id="a plain close behind an awaited entry",
    ),
    pytest.param(
        PLAIN_CLOSE_BEHIND_AN_AWAITED_ENTRY_OF_UNREAD_FILL_MIRRORED,
        id="a plain close behind an awaited entry, mirrored",
    ),
    pytest.param(
        CLOSE_BESIDE_AN_ENTRY_OF_UNREAD_FILL_GIVING_A_CAPPED_EXIT_ROOM,
        id="a close beside an entry giving a capped exit room, in batches",
    ),
    pytest.param(
        EXITS_OF_A_BATCH_BEHIND_A_BATCH_OF_UNREAD_FILL,
        id="exits of a batch behind a batch of unread fill",
    ),
    pytest.param(
        CLOSE_READ_AGAIN_AFTER_AN_ENTRY_OF_UNREAD_FILL,
        id="a close read again after a read made earlier in the cycle",
    ),
    pytest.param(
        CLOSES_OF_FIVE_PROFILES_BEHIND_AN_AWAITED_ENTRY_OF_UNREAD_FILL,
        id="closes of five profiles behind an awaited entry",
    ),
    pytest.param(EXIT_OVER_AN_ENTRY_OF_UNREAD_FILL, id="an exit over its entry"),
    pytest.param(
        EXIT_OVER_AN_ENTRY_FILLED_IN_PART_UNREAD,
        id="an exit over its entry filled in part, the fill unread",
    ),
]
SIZED_AS_FILLED = [
    pytest.param(CLOSE_BEHIND_AN_ENTRY_OF_UNREAD_FILL, id="a close"),
    pytest.param(CLOSE_BEHIND_AN_ENTRY_OF_UNREAD_FILL_MIRRORED, id="a close, mirrored"),
    pytest.param(
        CLOSE_BEHIND_AN_ENTRY_OF_UNREAD_FILL_IN_ONE_BATCH, id="a close in one batch"
    ),
    pytest.param(
        CLOSES_OF_FIVE_PROFILES_BEHIND_AN_ENTRY_OF_UNREAD_FILL,
        id="closes of five profiles",
    ),
]
FLAT_NET_MIRRORED_IN_ONE_BATCH = _in_one_batch(FLAT_NET_MIRRORED)
FLAT_NET_OF_FOUR_PROFILES_IN_ONE_BATCH = _in_one_batch(FLAT_NET_OF_FOUR_PROFILES)
FLAT_NET_OF_FIVE_PROFILES_IN_ONE_BATCH = _in_one_batch(FLAT_NET_OF_FIVE_PROFILES)
FLAT_NET_WHOSE_CAPPED_EXIT_SORTS_FIRST_IN_ONE_BATCH = _in_one_batch(
    FLAT_NET_WHOSE_CAPPED_EXIT_SORTS_FIRST
)
FLAT_NET_WHOSE_CAPPED_EXIT_SORTS_LAST_IN_ONE_BATCH = _in_one_batch(
    FLAT_NET_WHOSE_CAPPED_EXIT_SORTS_LAST
)
FLAT_NET_BESIDE_A_TAKE_PROFIT_OF_THE_ENTRY_IN_ONE_BATCH = _in_one_batch(
    FLAT_NET_BESIDE_A_TAKE_PROFIT_OF_THE_ENTRY
)
ROOM_KEPT = [
    pytest.param(FLAT_NET, id="a flat net of three profiles"),
    pytest.param(FLAT_NET_IN_ONE_BATCH, id="a flat net of three profiles in one batch"),
    pytest.param(FLAT_NET_MIRRORED, id="a flat net, mirrored"),
    pytest.param(
        FLAT_NET_MIRRORED_IN_ONE_BATCH, id="a flat net, mirrored, in one batch"
    ),
    pytest.param(FLAT_NET_OF_FOUR_PROFILES, id="a flat net of four profiles"),
    pytest.param(
        FLAT_NET_OF_FOUR_PROFILES_IN_ONE_BATCH,
        id="a flat net of four profiles in one batch",
    ),
    pytest.param(FLAT_NET_OF_FIVE_PROFILES, id="a flat net of five profiles"),
    pytest.param(
        FLAT_NET_OF_FIVE_PROFILES_IN_ONE_BATCH,
        id="a flat net of five profiles in one batch",
    ),
    pytest.param(
        FLAT_NET_WHOSE_CAPPED_EXIT_SORTS_FIRST,
        id="a flat net whose capped exit's tag sorts first",
    ),
    pytest.param(
        FLAT_NET_WHOSE_CAPPED_EXIT_SORTS_FIRST_IN_ONE_BATCH,
        id="a flat net whose capped exit's tag sorts first, in one batch",
    ),
    pytest.param(
        FLAT_NET_WHOSE_CAPPED_EXIT_SORTS_LAST,
        id="a flat net whose capped exit's tag sorts last",
    ),
    pytest.param(
        FLAT_NET_WHOSE_CAPPED_EXIT_SORTS_LAST_IN_ONE_BATCH,
        id="a flat net whose capped exit's tag sorts last, in one batch",
    ),
    pytest.param(
        FLAT_NET_BESIDE_A_TAKE_PROFIT_OF_THE_ENTRY_IN_ONE_BATCH,
        id="a flat net beside a take-profit of the entry, in one batch",
    ),
    pytest.param(
        PLAIN_EXIT_TAKING_THE_ROOM_OF_A_CAPPED_EXIT,
        id="a plain exit taking the room of a capped exit",
    ),
    pytest.param(
        ENTRY_SHORT_OF_GIVING_ROOM_WHOSE_FILL_IS_UNREAD,
        id="an entry short of giving room, its fill unread",
    ),
]
ROOM_KEPT_AS_LISTED = [
    pytest.param(
        FLAT_NET_BESIDE_A_TAKE_PROFIT_OF_THE_ENTRY,
        id="a flat net beside a take-profit booked after its entry",
    ),
]
ROOM_KEPT_BEYOND_THE_SEARCH = [
    pytest.param(
        FLAT_NET_OF_TEN_ORDERS,
        replace(FLAT_NET_OF_TEN_ORDERS, bookings=FLAT_NET_OF_TEN_ORDERS.bookings[::-1]),
        id="a flat net of ten market orders",
    ),
    pytest.param(
        FLAT_NET_OF_TWELVE_ORDERS,
        replace(
            FLAT_NET_OF_TWELVE_ORDERS, bookings=FLAT_NET_OF_TWELVE_ORDERS.bookings[::-1]
        ),
        id="a flat net of twelve market orders",
    ),
]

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


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(
    ("scenario", "calls"),
    [
        pytest.param(
            T5,
            [
                [(A, SELL, 1, REDUCE_ONLY)],
                [(C, SELL, 2, REDUCE_ONLY)],
                [(B, SELL, 1, PLAIN)],
            ],
            id="T5, each order booked as its own action",
        ),
        pytest.param(
            T5_IN_ONE_BATCH,
            [
                [
                    (A, SELL, 1, REDUCE_ONLY),
                    (C, SELL, 2, REDUCE_ONLY),
                    (B, SELL, 1, PLAIN),
                ]
            ],
            id="T5 booked as one batch",
        ),
        pytest.param(
            EXITS_OF_TWO_SYMBOLS_IN_ONE_BATCH,
            [[(A, SELL, 1, REDUCE_ONLY), (A, SELL, 1, REDUCE_ONLY)]],
            id="a batch of exits of two symbols",
        ),
        pytest.param(
            TWO_EXITS_IN_ONE_BATCH,
            [[(A, SELL, 1, REDUCE_ONLY), (C, SELL, 1, REDUCE_ONLY)]],
            id="a batch of two exits within the position",
        ),
        pytest.param(
            EXIT_AND_AN_ENTRY_GIVING_IT_ROOM_IN_ONE_BATCH,
            [
                [(A, SELL, 1, REDUCE_ONLY), (C, BUY, 1, PLAIN)],
                [(A, SELL, 1, REDUCE_ONLY)],
            ],
            id="a batch of an exit and an entry giving it room",
        ),
        pytest.param(
            TWO_EXITS_IN_ONE_BATCH_ON_AN_ACCOUNT_LISTING_NO_OPEN_ORDERS,
            [[(A, SELL, 1, REDUCE_ONLY)], [(C, SELL, 1, REDUCE_ONLY)]],
            id="a batch of two exits on an account listing no open orders",
        ),
        pytest.param(
            A_CAPPED_EXIT_AND_AN_UNCAPPED_ONE_SHARING_A_SIDE,
            [[(B, SELL, 1, REDUCE_ONLY)], [(A, SELL, 1, PLAIN)]],
            id="a capped exit before an uncapped one of an earlier tag",
        ),
        pytest.param(
            A_BATCH_BESIDE_A_CAPPED_EXIT_THE_POSITION_COVERS,
            [
                [(A, SELL, 1, REDUCE_ONLY), (C, SELL, 1, REDUCE_ONLY)],
                [(B, SELL, 1, REDUCE_ONLY)],
            ],
            id="a batch kept whole beside a capped exit the position also covers",
        ),
        pytest.param(
            A_BATCH_BESIDE_AN_UNCAPPED_EXIT_THE_POSITION_COVERS,
            [
                [(A, SELL, 1, REDUCE_ONLY), (C, SELL, 1, REDUCE_ONLY)],
                [(B, SELL, 1, REDUCE_ONLY)],
            ],
            id="a batch kept whole beside an uncapped exit the position also covers",
        ),
        pytest.param(
            A_BATCH_BESIDE_A_CAPPED_EXIT_ON_UNREAD_POSITIONS,
            [
                [(A, SELL, 1, REDUCE_ONLY)],
                [(B, SELL, 1, REDUCE_ONLY)],
                [(C, SELL, 1, REDUCE_ONLY)],
            ],
            id="a batch split beside a capped exit ranked first on unread positions",
        ),
        pytest.param(
            A_BATCH_BESIDE_A_CAPPED_EXIT_OF_THE_OTHER_SIDE_ON_UNREAD_POSITIONS,
            [
                [(A, SELL, 1, REDUCE_ONLY), (C, SELL, 1, REDUCE_ONLY)],
                [(B, BUY, 1, REDUCE_ONLY)],
            ],
            id="a batch kept whole beside an exit of the other side on unread positions",
        ),
        pytest.param(
            AN_ENTRY_GIVING_ROOM_AND_AN_ENTRY_AN_EXIT_WAITS_ON,
            [[(C, BUY, 1, PLAIN)], [(B, SELL, 1, PLAIN)], [(A, SELL, 1, REDUCE_ONLY)]],
            id="an entry giving room before an entry an exit waits on",
        ),
        pytest.param(
            A_PLAIN_PART_AND_AN_ENTRY_AN_EXIT_WAITS_ON,
            [
                [(A, SELL, 1, REDUCE_ONLY)],
                [(C, SELL, 1, PLAIN)],
                [(A, SELL, 1, PLAIN)],
                [(B, SELL, 1, PLAIN)],
            ],
            id="an entry an exit waits on before a plain part",
        ),
        pytest.param(
            A_PLAIN_PART_AND_AN_ENTRY_TAKING_ROOM,
            [[(A, SELL, 1, REDUCE_ONLY)], [(A, SELL, 1, PLAIN)], [(B, SELL, 1, PLAIN)]],
            id="a plain part before another entry",
        ),
        pytest.param(
            A_CAPPED_EXIT_AND_THE_ENTRY_GIVING_IT_ROOM,
            [
                [(A, SELL, 1, REDUCE_ONLY)],
                [(C, BUY, 1, PLAIN)],
                [(A, SELL, 1, REDUCE_ONLY)],
            ],
            id="a reducing piece before the entry giving its exit room",
        ),
        pytest.param(
            A_REDUCING_PIECE_AND_AN_ENTRY_AN_EXIT_WAITS_ON,
            [[(C, SELL, 1, REDUCE_ONLY)], [(B, SELL, 1, PLAIN)], [(A, SELL, 1, PLAIN)]],
            id="a reducing piece before an entry an exit waits on",
        ),
        pytest.param(
            A_BATCH_OF_AN_EXIT_AND_AN_ENTRY_TAKING_ITS_ROOM,
            [[(A, SELL, 1, REDUCE_ONLY)], [(A, SELL, 1, PLAIN)], [(B, SELL, 1, PLAIN)]],
            id="a batch's entry taking its exit's room kept out of the exit's call",
        ),
        pytest.param(
            TWO_EXITS_IN_ONE_BATCH_BESIDE_A_RESTING_TAKE_PROFIT,
            [[(A, SELL, 1, REDUCE_ONLY)], [(C, SELL, 1, REDUCE_ONLY)]],
            id="a batch of two exits beside a resting take-profit",
        ),
        pytest.param(
            FLAT_NET,
            [
                [(A, SELL, 1, PLAIN)],
                [(B, BUY, 1, REDUCE_ONLY)],
                [(C, BUY, 2, PLAIN)],
            ],
            id="a plain exit giving a capped exit room before the entry taking it",
        ),
        pytest.param(
            FLAT_NET_IN_ONE_BATCH,
            [
                [(A, SELL, 1, PLAIN)],
                [(B, BUY, 1, REDUCE_ONLY), (C, BUY, 2, PLAIN)],
            ],
            id="the same in one batch, the entry riding the capped exit's call",
        ),
        pytest.param(
            FLAT_NET_MIRRORED,
            [
                [(A, BUY, 1, PLAIN)],
                [(B, SELL, 1, REDUCE_ONLY)],
                [(C, SELL, 2, PLAIN)],
            ],
            id="the same mirrored",
        ),
        pytest.param(
            FLAT_NET_OF_FIVE_PROFILES,
            [
                [(A, SELL, 1, PLAIN)],
                [(B, BUY, 1, REDUCE_ONLY)],
                [(D, SELL, 1, PLAIN)],
                [(E, BUY, 1, REDUCE_ONLY)],
                [(C, BUY, 3, PLAIN)],
            ],
            id="each plain exit giving a capped exit room before the entry",
        ),
        pytest.param(
            FLAT_NET_WHOSE_CAPPED_EXIT_SORTS_LAST_IN_ONE_BATCH,
            [
                [(A, SELL, 1, PLAIN)],
                [(C, BUY, 1, REDUCE_ONLY), (B, BUY, 2, PLAIN)],
            ],
            id="a capped exit of the last tag given room before an earlier tag's entry",
        ),
        pytest.param(
            PLAIN_EXIT_TAKING_THE_ROOM_OF_A_CAPPED_EXIT,
            [
                [(B, SELL, 1, PLAIN)],
                [(D, BUY, 1, REDUCE_ONLY)],
                [(A, BUY, 1, PLAIN)],
            ],
            id="a plain exit giving room before an earlier tag's plain exit taking it",
        ),
        pytest.param(
            TWIN_PLAIN_EXITS_ONE_AWAITED_BY_AN_ENTRY,
            TWIN_EXITS_BEFORE_THE_ENTRY_AWAITING_ONE,
            id="of twin plain exits the one an entry waits on goes last, booked first",
        ),
        pytest.param(
            TWIN_PLAIN_EXITS_ONE_AWAITED_BY_AN_ENTRY_LISTED_AGAIN,
            TWIN_EXITS_BEFORE_THE_ENTRY_AWAITING_ONE,
            id="of twin plain exits the one an entry waits on goes last, booked second",
        ),
        pytest.param(
            CLOSE_BESIDE_AN_ENTRY_GIVING_IT_PART_OF_ITS_ROOM,
            [[(D, BUY, 2, PLAIN)], [(B, SELL, 2, PLAIN)]],
            id="a plain close before an entry giving it part of its room",
        ),
        pytest.param(
            CLOSE_BESIDE_AN_ENTRY_GIVING_IT_PART_OF_ITS_ROOM_MIRRORED,
            [[(D, SELL, 2, PLAIN)], [(B, BUY, 2, PLAIN)]],
            id="the same mirrored",
        ),
        pytest.param(
            CLOSE_BESIDE_AN_ENTRY_OF_READ_FILL_GIVING_IT_PART_OF_ITS_ROOM,
            [[(D, BUY, 2, PLAIN)], [(B, SELL, 2, PLAIN)]],
            id="the same with the entry's fill read",
        ),
        pytest.param(
            CLOSE_BESIDE_AN_ENTRY_GIVING_IT_PART_OF_ITS_ROOM_IN_ONE_BATCH,
            [[(D, BUY, 2, PLAIN)], [(B, SELL, 2, PLAIN)]],
            id="the same in one batch",
        ),
        pytest.param(
            CLOSES_OF_FOUR_PROFILES_BESIDE_AN_ENTRY_GIVING_PART_OF_THEIR_ROOM,
            [[(D, BUY, 1, PLAIN)], [(E, BUY, 1, PLAIN)], [(B, SELL, 2, PLAIN)]],
            id="plain closes of four profiles before an entry giving part of their room",
        ),
        pytest.param(
            CLOSES_OF_FIVE_PROFILES_BESIDE_AN_ENTRY_GIVING_PART_OF_THEIR_ROOM,
            [[(D, BUY, 1, PLAIN)], [(E, BUY, 2, PLAIN)], [(B, SELL, 2, PLAIN)]],
            id="plain closes of five profiles before an entry giving part of their room",
        ),
        pytest.param(
            CLOSE_BESIDE_AN_ENTRY_GIVING_IT_ALL_ITS_ROOM,
            [[(B, SELL, 3, PLAIN)], [(D, BUY, 2, REDUCE_ONLY)]],
            id="an entry giving a close all its room before it",
        ),
        pytest.param(
            CLOSE_BEHIND_AN_ENTRY_OF_UNREAD_FILL,
            [[(C, BUY, 3, PLAIN)], [(B, SELL, 3, REDUCE_ONLY)]],
            id="a close sized as if the entry before it of unread fill filled",
        ),
        pytest.param(
            CLOSES_OF_FIVE_PROFILES_BEHIND_AN_ENTRY_OF_UNREAD_FILL,
            [
                [(D, BUY, 3, PLAIN)],
                [(A, SELL, 1, REDUCE_ONLY)],
                [(B, SELL, 2, REDUCE_ONLY)],
            ],
            id="closes of five profiles sized as if the entry of unread fill filled",
        ),
        pytest.param(
            BATCH_BESIDE_AN_EARLIER_TAG_BEHIND_AN_ENTRY_OF_UNREAD_FILL,
            [
                [(E, BUY, 3, PLAIN)],
                [(A, SELL, 1, REDUCE_ONLY), (C, SELL, 1, REDUCE_ONLY)],
                [(B, SELL, 1, REDUCE_ONLY)],
            ],
            id="a batch kept whole beside an earlier tag behind an entry of unread fill",
        ),
        pytest.param(
            BATCH_BESIDE_AN_EARLIER_TAG_WAITING_ON_IT,
            [
                [(C, SELL, 1, REDUCE_ONLY), (E, SELL, 1, REDUCE_ONLY)],
                [(B, SELL, 1, PLAIN)],
            ],
            id="a batch kept whole beside an earlier tag's exit waiting on it",
        ),
        pytest.param(
            EXIT_OVER_AN_ENTRY_OF_UNREAD_FILL,
            [[(C, BUY, 1, PLAIN)], [(B, SELL, 1, REDUCE_ONLY)], [(B, SELL, 2, PLAIN)]],
            id="an exit waiting on an entry of unread fill, its plain rest behind the read",
        ),
        pytest.param(
            EXIT_OVER_AN_ENTRY_OF_UNREAD_FILL_ON_AN_UNREADABLE_POSITION,
            [[(C, BUY, 1, PLAIN)]],
            id="the same, the read failing, the part beyond every outcome cut",
        ),
        pytest.param(
            PLAIN_CLOSE_BEHIND_AN_AWAITED_ENTRY_OF_UNREAD_FILL,
            [[(A, BUY, 1, PLAIN)], [(B, BUY, 3, PLAIN)], [(D, SELL, 1, REDUCE_ONLY)]],
            id="a plain close behind the read after an awaited entry of unread fill",
        ),
        pytest.param(
            PLAIN_CLOSE_BEHIND_AN_AWAITED_ENTRY_OF_UNREAD_FILL_MIRRORED,
            [[(A, SELL, 1, PLAIN)], [(B, SELL, 3, PLAIN)], [(D, BUY, 1, REDUCE_ONLY)]],
            id="the same mirrored",
        ),
        pytest.param(
            CLOSE_BESIDE_AN_ENTRY_OF_UNREAD_FILL_GIVING_A_CAPPED_EXIT_ROOM,
            [
                [(A, BUY, 1, REDUCE_ONLY)],
                [(E, BUY, 1, REDUCE_ONLY)],
                [(C, BUY, 3, PLAIN)],
                [(D, SELL, 1, REDUCE_ONLY)],
                [(E, BUY, 1, PLAIN)],
            ],
            id="a close's plain rest behind the read after an entry of unread fill",
        ),
        pytest.param(
            CLOSE_READ_AGAIN_AFTER_AN_ENTRY_OF_UNREAD_FILL,
            [[(A, SELL, 1, PLAIN)], [(E, BUY, 3, PLAIN)], [(D, BUY, 2, PLAIN)]],
            id="a close behind a second read after an entry of unread fill",
        ),
        pytest.param(
            PLAIN_EXITS_BESIDE_ENTRIES_OF_UNREAD_FILL,
            [
                [(D, BUY, 1, PLAIN)],
                [(D, BUY, 1, PLAIN)],
                [(E, BUY, 1, PLAIN)],
                [(E, SELL, 1, PLAIN)],
            ],
            id="plain exits before the other side's entries of unread fill",
        ),
        pytest.param(
            EXIT_OVER_AN_ENTRY_FILLED_IN_PART_UNREAD,
            [[(C, BUY, 2, PLAIN)], [(B, SELL, 1, REDUCE_ONLY)], [(B, SELL, 2, PLAIN)]],
            id="an exit sized from the read before its reduce-only part, the entry filled in part unread",
        ),
        pytest.param(
            ENTRY_SHORT_OF_GIVING_ROOM_WHOSE_FILL_IS_UNREAD,
            [[(B, SELL, 1, PLAIN)], [(D, BUY, 2, PLAIN)]],
            id="a plain exit before an entry short of giving it room",
        ),
    ],
)
async def test_the_calls_the_venue_receives(scenario, calls, run, outcomes):
    outcome = await outcomes.of(scenario, run)

    assert calls_of(outcome) == calls


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", [*ROOM_KEPT, *ROOM_KEPT_AS_LISTED])
async def test_an_exit_is_sent_before_an_order_takes_the_room_it_needs(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert_scenario_delivered(scenario, outcome)
    assert _levels_of(outcome, CUT) == []


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", ROOM_KEPT)
async def test_the_room_an_exit_needs_is_kept_in_every_listing(scenario, run):
    await assert_listing_independent(scenario, run)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(("scenario", "listed"), ROOM_KEPT_BEYOND_THE_SEARCH)
async def test_a_lane_past_the_search_bound_delivers_every_exit_in_both_listings(
    scenario, listed, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert_scenario_delivered(scenario, outcome)
    await assert_listing_ends_alike(scenario, listed, outcome, run)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", PLAIN_BEFORE_PARTIAL_ROOM)
async def test_an_exit_an_entry_leaves_short_of_room_goes_plain_before_it(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert_scenario_delivered(scenario, outcome)
    assert _levels_of(outcome, CUT) == []


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", PLAIN_BEFORE_PARTIAL_ROOM)
async def test_an_exit_an_entry_leaves_short_of_room_ends_alike_in_every_listing(
    scenario, run
):
    await assert_listing_independent(scenario, run)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", SIZED_AS_FILLED)
async def test_an_exit_behind_an_order_of_unread_fill_is_sized_as_if_it_filled(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert_scenario_delivered(scenario, outcome)
    assert _levels_of(outcome, CUT) == []


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", SIZED_AS_FILLED)
async def test_an_exit_behind_an_order_of_unread_fill_ends_alike_in_every_listing(
    scenario, run
):
    await assert_listing_independent(scenario, run)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize("scenario", RANGE_RESOLVED_BY_THE_READ)
async def test_a_plain_part_behind_an_answer_unknown_goes_behind_the_position_read(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert_scenario_delivered(scenario, outcome)
    assert _levels_of(outcome, CUT) == []


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(
            CLOSE_BESIDE_AN_ENTRY_OF_UNREAD_FILL_GIVING_A_CAPPED_EXIT_ROOM,
            id="a close beside an entry giving a capped exit room, in batches",
        ),
        pytest.param(
            PLAIN_EXITS_BESIDE_ENTRIES_OF_UNREAD_FILL,
            id="plain exits beside entries of unread fill",
        ),
    ],
)
async def test_a_range_read_ends_alike_in_every_listing(scenario, run):
    await assert_listing_independent(scenario, run)


@pytest.mark.parametrize("run", RUNNERS)
async def test_a_plain_exit_is_not_displaced_by_an_entry_of_the_other_side(
    run, outcomes
):
    outcome = await outcomes.of(PLAIN_EXITS_BESIDE_ENTRIES_OF_UNREAD_FILL, run)

    assert_scenario_delivered(PLAIN_EXITS_BESIDE_ENTRIES_OF_UNREAD_FILL, outcome)
    assert _sent(outcome)[:2] == [(D, BUY, 1, PLAIN), (D, BUY, 1, PLAIN)]


@pytest.mark.parametrize("run", RUNNERS)
async def test_an_exit_behind_an_order_of_unread_fill_is_cut_beyond_every_outcome_when_the_read_fails(
    run, outcomes
):
    scenario = EXIT_OVER_AN_ENTRY_OF_UNREAD_FILL_ON_AN_UNREADABLE_POSITION

    outcome = await outcomes.of(scenario, run)

    assert_scenario_delivered(scenario, outcome)
    assert _levels_naming(outcome, B, CUT) == ["WARNING"]


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(
    ("scenario", "kinds"),
    [
        pytest.param(
            EXIT_THEN_ITS_CANCEL, [MARKET, CANCEL], id="an exit, then a cancel"
        ),
        pytest.param(
            CANCEL_THEN_ITS_EXIT, [CANCEL, MARKET], id="a cancel, then an exit"
        ),
    ],
)
async def test_a_cancel_of_the_symbol_keeps_its_place_among_the_exits(
    scenario, kinds, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert [arrival.kind for arrival in outcome.arrivals] == kinds
    assert_scenario_delivered(scenario, outcome)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(
    ("scenario", "reads"),
    [
        pytest.param(T5, 0, id="no plain part"),
        pytest.param(EXIT_WITH_A_PLAIN_PART, 1, id="one plain part"),
        pytest.param(
            TWO_PLAIN_PARTS_OF_ONE_SYMBOL, 1, id="two plain parts of a symbol"
        ),
        pytest.param(EXITS_OF_A_POSITION_TAKEN_OFF, 0, id="a reduce-only part refused"),
        pytest.param(
            CLOSE_READ_AGAIN_AFTER_AN_ENTRY_OF_UNREAD_FILL,
            2,
            id="read again after an answer unknown",
        ),
        pytest.param(
            EXITS_OF_A_BATCH_BEHIND_A_BATCH_OF_UNREAD_FILL,
            2,
            id="read again behind a second batch of unread fill",
        ),
    ],
)
async def test_the_position_is_read_before_the_first_plain_part_and_after_each_unread_fill(
    scenario, reads, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert outcome.position_reads == reads


@pytest.mark.parametrize("run", RUNNERS)
async def test_a_plain_part_goes_once_nothing_more_reduces(run, outcomes):
    outcome = await outcomes.of(TWO_PLAIN_PARTS_OF_ONE_SYMBOL, run)

    assert_scenario_delivered(TWO_PLAIN_PARTS_OF_ONE_SYMBOL, outcome)
    assert _sent(outcome) == [
        (A, SELL, 1, PLAIN),
        (B, BUY, 1, REDUCE_ONLY),
        (B, BUY, 1, PLAIN),
        (C, SELL, 1, REDUCE_ONLY),
    ]


@pytest.mark.parametrize("run", RUNNERS)
async def test_an_exit_whose_reduce_only_part_is_refused_holds_the_symbols_exits(
    run, outcomes
):
    outcome = await outcomes.of(EXITS_OF_A_POSITION_TAKEN_OFF, run)

    assert _levels_naming(outcome, A) == ["ERROR"]
    assert _levels_naming(outcome, B, CUT) == ["WARNING"]
    assert _sent(outcome) == [(A, BUY, 1, REDUCE_ONLY)]


@pytest.mark.parametrize("run", RUNNERS)
async def test_each_refused_exit_is_one_error(run, outcomes):
    outcome = await outcomes.of(OPPOSITE_EXITS_WITHOUT_FREE_MARGIN, run)

    assert _levels_naming(outcome, A) == ["ERROR"]
    assert _levels_naming(outcome, B) == ["ERROR"]


@pytest.mark.parametrize("run", RUNNERS)
async def test_an_entry_refused_for_margin_joins_the_cycles_one_warning(run, outcomes):
    outcome = await outcomes.of(T5_WITHOUT_FREE_MARGIN, run)

    assert _levels_of(outcome, FULLY_COMMITTED) == ["WARNING"]
    assert _levels_naming(outcome, A) == []


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(
    ("scenario", "sends"),
    [
        pytest.param(
            TAKE_PROFIT_IN_A_BATCH_LED_BY_A_PLAIN_EXIT_OF_ANOTHER_SYMBOL,
            {A: [(SELL, 2, REDUCE_ONLY, LIMIT)], B: [(BUY, 1, PLAIN, MARKET)]},
            id="a take-profit within the position sent behind a plain exit of its batch",
        ),
        pytest.param(
            TWO_TAKE_PROFITS_IN_ONE_BATCH_ABOVE_THE_POSITION,
            {A: [(SELL, 3, REDUCE_ONLY, LIMIT)], C: [(SELL, 2, REDUCE_ONLY, LIMIT)]},
            id="two take-profits of one batch above the position",
        ),
        pytest.param(
            TWO_TAKE_PROFITS_SHARING_A_POSITION_SHORT_OF_BOTH,
            {A: [(SELL, 1, REDUCE_ONLY, LIMIT)]},
            id="two take-profits sharing a position short of both, the later tag first",
        ),
    ],
)
async def test_resting_exits_rest_within_the_position(scenario, sends, run, outcomes):
    outcome = await outcomes.of(scenario, run)

    assert outcome.sends() == sends


@pytest.mark.parametrize("run", RUNNERS)
async def test_a_plain_take_profit_under_the_minimum_order_value_is_a_denied_exit(
    run, outcomes
):
    outcome = await outcomes.of(PLAIN_TAKE_PROFIT_UNDER_THE_MINIMUM_ORDER_VALUE, run)

    assert outcome.sends() == {}
    assert _levels_naming(outcome, A) == ["ERROR"]


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(TAKE_PROFIT_THEN_AN_EXIT, id="booked alone"),
        pytest.param(TAKE_PROFIT_IN_A_BATCH_THEN_AN_EXIT, id="booked in a batch"),
    ],
)
async def test_a_profiles_take_profit_keeps_its_place_ahead_of_its_later_exit(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert [arrival.kind for arrival in outcome.arrivals] == [LIMIT, MARKET]


@pytest.mark.parametrize("run", RUNNERS)
async def test_two_take_profits_each_before_its_profiles_entry_reach_the_venue(
    run, outcomes
):
    outcome = await outcomes.of(TWO_TAKE_PROFITS_EACH_BEFORE_ITS_PROFILES_ENTRY, run)

    assert _kinds_sent(outcome) == [
        (A, SELL, LIMIT),
        (A, SELL, MARKET),
        (B, SELL, MARKET),
    ]
    assert _levels_naming(outcome, B, CUT) == ["WARNING"]


@pytest.mark.parametrize("run", RUNNERS)
async def test_two_take_profits_each_before_its_profiles_entry_end_alike_listed_again(
    run, outcomes
):
    outcome = await outcomes.of(TWO_TAKE_PROFITS_EACH_BEFORE_ITS_PROFILES_ENTRY, run)

    await assert_listing_ends_alike(
        TWO_TAKE_PROFITS_EACH_BEFORE_ITS_PROFILES_ENTRY,
        TWO_TAKE_PROFITS_LISTED_AGAIN,
        outcome,
        run,
    )


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(
    ("scenario", "arrivals"),
    [
        pytest.param(
            ONE_PROFILES_EXITS_OF_TWO_SIDES_ON_TWO_SYMBOLS,
            [(ETH, BUY, 1), (BTC, SELL, 1)],
            id="the side, buy before sell",
        ),
        pytest.param(
            TWO_EXITS_OF_ONE_PROFILE_ON_ONE_SYMBOL,
            [(BTC, SELL, 1), (BTC, SELL, 2)],
            id="the size, the smaller first",
        ),
        pytest.param(
            ONE_PROFILES_EXITS_OF_ONE_SIDE_ON_TWO_SYMBOLS,
            [(BTC, SELL, 1), (ETH, SELL, 1)],
            id="the booking index, the earlier first",
        ),
    ],
)
async def test_the_tie_between_one_profiles_exits_at_the_venue(
    scenario, arrivals, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert _arrived(outcome) == arrivals


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(
            CAPPED_EXIT_BOOKED_APART_FROM_A_BATCH_OF_AN_UNCAPPED_CLOSE,
            id="a capped exit apart from a batch of an uncapped close, no free margin",
        ),
        pytest.param(
            CAPPED_EXIT_BOOKED_APART_WITH_FREE_MARGIN,
            id="a capped exit apart from a batch of an uncapped close, free margin",
        ),
    ],
)
async def test_a_capped_exit_takes_the_room_whatever_call_an_uncapped_one_rides(
    scenario, run
):
    await assert_listing_independent(scenario, run)


@pytest.mark.parametrize("run", RUNNERS)
async def test_among_identical_entries_the_one_an_exit_waits_on_gives_it_room_first(
    run, outcomes
):
    outcome = await outcomes.of(IDENTICAL_ENTRIES_ONE_AWAITED_BY_AN_EXIT, run)

    assert_scenario_delivered(IDENTICAL_ENTRIES_ONE_AWAITED_BY_AN_EXIT, outcome)
    await assert_listing_ends_alike(
        IDENTICAL_ENTRIES_ONE_AWAITED_BY_AN_EXIT,
        IDENTICAL_ENTRIES_ONE_AWAITED_BY_AN_EXIT_LISTED_AGAIN,
        outcome,
        run,
    )


@pytest.mark.parametrize("run", RUNNERS)
async def test_a_plain_take_profit_beyond_a_position_not_known_exactly_is_cut(
    run, outcomes
):
    outcome = await outcomes.of(
        PLAIN_TAKE_PROFIT_BEHIND_AN_ENTRY_WHOSE_FILL_IS_UNREAD, run
    )

    assert outcome.sends() == {B: [(BUY, 2, PLAIN, MARKET)]}
    assert _levels_naming(outcome, B, CUT) == ["WARNING"]


@pytest.mark.parametrize("run", RUNNERS)
async def test_a_resting_stop_rests_whatever_take_profits_cover_the_position(
    run, outcomes
):
    outcome = await outcomes.of(STOP_BESIDE_TAKE_PROFITS_COVERING_THE_POSITION, run)

    assert outcome.sends() == {B: [(SELL, 1, REDUCE_ONLY, TRIGGER)]}


@pytest.mark.parametrize("run", RUNNERS)
async def test_an_exit_behind_a_close_of_a_share_behind_an_entry_of_unread_fill(
    run, outcomes
):
    outcome = await outcomes.of(
        EXIT_BEHIND_A_CLOSE_OF_A_SHARE_BEHIND_AN_ENTRY_OF_UNREAD_FILL, run
    )

    assert_scenario_delivered(
        EXIT_BEHIND_A_CLOSE_OF_A_SHARE_BEHIND_AN_ENTRY_OF_UNREAD_FILL, outcome
    )
    assert _levels_naming(outcome, A, CUT) == []


def _arrived(outcome: Outcome) -> list[tuple[Symbol, OrderSide, float]]:
    return [
        (arrival.symbol, arrival.side, arrival.steps / STEPS_PER_UNIT)
        for arrival in outcome.arrivals
        if not arrival.resend
    ]


def _sent(outcome: Outcome) -> list[tuple[str | None, OrderSide, float, bool]]:
    return [
        (arrival.tag, arrival.side, arrival.steps / STEPS_PER_UNIT, arrival.reduce_only)
        for arrival in outcome.arrivals
        if not arrival.resend
    ]


def _levels_naming(outcome: Outcome, tag: str, text: str = "") -> list[str]:
    return [
        record.levelname
        for record in outcome.records
        if _names(record.getMessage(), tag)
        and text in record.getMessage()
        and record.levelno >= logging.WARNING
    ]


def _names(message: str, tag: str) -> bool:
    return f"@{tag}" in message or f"profile {tag}" in message


def _kinds_sent(outcome: Outcome) -> list[tuple[str | None, OrderSide, OrderKind]]:
    return [
        (arrival.tag, arrival.side, arrival.kind)
        for arrival in outcome.arrivals
        if not arrival.resend
    ]


def _levels_of(outcome: Outcome, text: str) -> list[str]:
    return [
        record.levelname for record in outcome.records if text in record.getMessage()
    ]
