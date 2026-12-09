from dataclasses import replace
from functools import partial
from itertools import chain
from logging import ERROR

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
    assert_listing_ends_alike,
    assert_listing_independent,
    assert_no_position_refusal,
    assert_scenario_delivered,
)
from venue_scenario_helpers import (
    PLAIN,
    PROFILE_TAGS,
    REDUCE_ONLY,
    SHORT_TAKE_PROFIT_PRICE,
    A,
    B,
    Batch,
    Booked,
    C,
    D,
    E,
    EndState,
    RestingOrder,
    Scenario,
    calls_of,
    closes,
    closes_position,
    exits,
    market_entry,
    reorderings,
    resting_exit,
    run_in_backtest,
    run_in_live_cycles,
)

from robottraderslab.strategies import PositionSide

pytestmark = pytest.mark.looptime

MARKET = OrderKind.MARKET
TRIGGER = OrderKind.TRIGGER
SHORT = PositionSide.SHORT
LONG = PositionSide.LONG
D_CLOSE = "d close"
D_ENTRY = "d entry"
E_ENTRY = "e entry"
B_ENTRY = "b entry"
A_ENTRY = "a entry"
C_EXIT = "c exit"
C_TAKE_PROFIT = "c take-profit"
A_TAKE_PROFIT = "a take-profit"
E_TAKE_PROFIT = "e take-profit"
D_TAKE_PROFIT = "d take-profit"
LIMIT = OrderKind.LIMIT
D_EXIT = "d exit"
FIRST_ENTRY = "first entry"
ENTRY_AND_EXIT = "entry and exit"
HALF = 0.5
B_EXIT = "b exit"
D_LAST_ENTRY = "d last entry"
B_TAKE_PROFIT = "b take-profit"
ENTRIES_PAST_THE_BOUND = 10
C_TRIGGER = "c trigger"
D_TRIGGER = "d trigger"
CLOSE_AND_TRIGGER = "close and trigger"

ENTRY_IN_EXIT_ONLY_MODE_WHOSE_FILL_IS_UNREAD_BESIDE_A_HOLDERS_EXIT = Scenario(
    held={B: -1, E: 1, C: 2},
    bookings=(
        Batch(orders=(exits(B, 1, reduce_only=REDUCE_ONLY), market_entry(E, SELL, 2))),
        replace(closes_position(E, HALF), after=()),
        exits(C, 1, reduce_only=REDUCE_ONLY, after=()),
    ),
    venue=VenueOptions(answers={E: Answer.READS_NO_FILL}),
    restricted_to_exits=True,
    end=EndState(shares={B: -1, C: 1.5, E: -0.5}, venue=0),
)
ENTRY_IN_EXIT_ONLY_MODE_BESIDE_A_HOLDERS_EXIT = Scenario(
    held={C: 3},
    bookings=(market_entry(B, SELL, 3), exits(C, 2, reduce_only=REDUCE_ONLY)),
    venue=VenueOptions(answers={B: Answer.FILLS}),
    restricted_to_exits=True,
    end=EndState(shares={B: -1, C: 1}, venue=0),
    sends={
        B: ((SELL, 1, REDUCE_ONLY, MARKET),),
        C: ((SELL, 2, REDUCE_ONLY, MARKET),),
    },
)
CAPPED_EXIT_GIVEN_ROOM_BY_A_PLAIN_EXIT_WAITING_ON_ANOTHER = Scenario(
    held={C: -1, D: -1, A: 2},
    bookings=(
        exits(C, 1, reduce_only=REDUCE_ONLY, label=C_EXIT),
        exits(A, 2, after=(C_EXIT,)),
        exits(D, 1, reduce_only=REDUCE_ONLY),
    ),
    end=EndState(shares={C: -1}, venue=-1),
    sends={
        A: ((SELL, 2, PLAIN, MARKET),),
        D: ((BUY, 1, REDUCE_ONLY, MARKET),),
    },
)
CAPPED_EXIT_GIVEN_ROOM_LISTED_AGAIN = Scenario(
    held=CAPPED_EXIT_GIVEN_ROOM_BY_A_PLAIN_EXIT_WAITING_ON_ANOTHER.held,
    bookings=(
        exits(D, 1, reduce_only=REDUCE_ONLY),
        exits(C, 1, reduce_only=REDUCE_ONLY, label=C_EXIT),
        exits(A, 2, after=(C_EXIT,)),
    ),
)
EXIT_BESIDE_A_PROFILES_EXIT_WAITING_ON_ITS_TWIN = Scenario(
    held={B: -2, E: 2, C: 2, A: -1, D: -2},
    bookings=(
        exits(A, 1),
        exits(D, 1, after=(), label=D_EXIT),
        exits(D, 1, reduce_only=REDUCE_ONLY, after=(D_EXIT,)),
    ),
    end=EndState(shares={B: -2, C: 2, D: -1, E: 2}, venue=1),
    sends={
        A: ((BUY, 1, REDUCE_ONLY, MARKET),),
        D: ((BUY, 1, PLAIN, MARKET),),
    },
)
EXIT_BESIDE_A_PROFILES_EXIT_WAITING_ON_ITS_TWIN_LISTED_AGAIN = Scenario(
    held=EXIT_BESIDE_A_PROFILES_EXIT_WAITING_ON_ITS_TWIN.held,
    bookings=(
        exits(D, 1, after=(), label=D_EXIT),
        exits(D, 1, reduce_only=REDUCE_ONLY, after=(D_EXIT,)),
        exits(A, 1),
    ),
)
ENTRY_OF_A_HOLDER_BESIDE_A_CAPPED_EXIT_ON_ITS_OTHER_SIDE = Scenario(
    held={C: -2, D: 1, E: -3},
    bookings=(
        exits(D, 1, reduce_only=REDUCE_ONLY, label=D_EXIT),
        exits(C, 2, reduce_only=REDUCE_ONLY, after=(D_EXIT,)),
        market_entry(D, BUY, 3),
    ),
    venue=VenueOptions(answers={D: Answer.FILLS}),
    unreported=2,
    end=EndState(shares={D: 4, E: -3}, venue=3),
    sends={
        C: ((BUY, 2, REDUCE_ONLY, MARKET),),
        D: ((BUY, 3, PLAIN, MARKET),),
    },
)
ENTRY_OF_A_HOLDER_BESIDE_A_CAPPED_EXIT_LISTED_AGAIN = Scenario(
    held=ENTRY_OF_A_HOLDER_BESIDE_A_CAPPED_EXIT_ON_ITS_OTHER_SIDE.held,
    bookings=(
        market_entry(D, BUY, 3),
        exits(D, 1, reduce_only=REDUCE_ONLY, label=D_EXIT),
        exits(C, 2, reduce_only=REDUCE_ONLY, after=(D_EXIT,)),
    ),
    venue=ENTRY_OF_A_HOLDER_BESIDE_A_CAPPED_EXIT_ON_ITS_OTHER_SIDE.venue,
    unreported=2,
)
EXITS_WAITING_ON_ONE_BESIDE_AN_EARLIER_TAG = Scenario(
    held={C: -1, E: -2, A: -1, D: 2},
    bookings=(
        exits(C, 1, label=C_EXIT),
        exits(E, 1, reduce_only=REDUCE_ONLY, after=(C_EXIT,)),
        exits(E, 1, after=(C_EXIT,)),
        exits(A, 1),
    ),
    end=EndState(shares={D: 2}, venue=2),
    sends={
        A: ((BUY, 1, PLAIN, MARKET),),
        C: ((BUY, 1, REDUCE_ONLY, MARKET),),
        E: ((BUY, 1, REDUCE_ONLY, MARKET), (BUY, 1, PLAIN, MARKET)),
    },
)
EXITS_WAITING_ON_ONE_BESIDE_AN_EARLIER_TAG_LISTED_AGAIN = Scenario(
    held=EXITS_WAITING_ON_ONE_BESIDE_AN_EARLIER_TAG.held,
    bookings=(
        exits(A, 1),
        exits(C, 1, label=C_EXIT),
        exits(E, 1, after=(C_EXIT,)),
        exits(E, 1, reduce_only=REDUCE_ONLY, after=(C_EXIT,)),
    ),
)
CAPPED_EXIT_BESIDE_ENTRIES_FILLED_IN_PART = Scenario(
    held={B: 1, A: -2, C: 2},
    bookings=(
        market_entry(A, SELL, 1, label=FIRST_ENTRY),
        exits(B, 1, reduce_only=REDUCE_ONLY, after=(FIRST_ENTRY,)),
        Batch(orders=(market_entry(A, SELL, 2), exits(C, 1)), label=ENTRY_AND_EXIT),
        exits(C, 1, after=(ENTRY_AND_EXIT,)),
    ),
    venue=VenueOptions(answers={A: FillsPart(quantity=0.5)}),
    end=EndState(shares={A: -3, B: 0.5}, venue=-2.5),
    sends={
        A: ((SELL, 1, PLAIN, MARKET), (SELL, 2, PLAIN, MARKET)),
        B: ((SELL, 0.5, REDUCE_ONLY, MARKET),),
        C: ((SELL, 1, PLAIN, MARKET), (SELL, 1, PLAIN, MARKET)),
    },
)
CAPPED_EXIT_BESIDE_ENTRIES_FILLED_IN_PART_LISTED_AGAIN = Scenario(
    held=CAPPED_EXIT_BESIDE_ENTRIES_FILLED_IN_PART.held,
    bookings=(
        market_entry(A, SELL, 1, label=FIRST_ENTRY),
        Batch(orders=(exits(C, 1), market_entry(A, SELL, 2)), label=ENTRY_AND_EXIT),
        exits(B, 1, reduce_only=REDUCE_ONLY, after=(FIRST_ENTRY,)),
        exits(C, 1, after=(ENTRY_AND_EXIT,)),
    ),
    venue=CAPPED_EXIT_BESIDE_ENTRIES_FILLED_IN_PART.venue,
)
HOLDERS_EXIT_BOOKED_AFTER_AN_ENTRY_IN_EXIT_ONLY_MODE = Scenario(
    held={E: 2, D: 2, C: -3, B: 1},
    bookings=(
        market_entry(A, SELL, 2, label=A_ENTRY),
        Batch(
            orders=(
                resting_exit(A, SHORT, 1, reduce_only=REDUCE_ONLY),
                exits(E, 2, reduce_only=REDUCE_ONLY),
            ),
            after=(A_ENTRY,),
        ),
        market_entry(A, SELL, 2),
        exits(B, 1),
    ),
    venue=VenueOptions(answers={A: Answer.FILLS}, no_free_margin=True),
    restricted_to_exits=True,
    end=EndState(shares={C: -3, D: 2, E: 1}, venue=0),
    sends={
        B: ((SELL, 1, REDUCE_ONLY, MARKET),),
        E: ((SELL, 1, REDUCE_ONLY, MARKET),),
    },
)
HOLDERS_EXIT_BOOKED_AFTER_AN_ENTRY_LISTED_AGAIN = Scenario(
    held=HOLDERS_EXIT_BOOKED_AFTER_AN_ENTRY_IN_EXIT_ONLY_MODE.held,
    bookings=(
        market_entry(A, SELL, 2, label=A_ENTRY),
        exits(B, 1),
        market_entry(A, SELL, 2),
        Batch(
            orders=(
                exits(E, 2, reduce_only=REDUCE_ONLY),
                resting_exit(A, SHORT, 1, reduce_only=REDUCE_ONLY),
            ),
            after=(A_ENTRY,),
        ),
    ),
    venue=HOLDERS_EXIT_BOOKED_AFTER_AN_ENTRY_IN_EXIT_ONLY_MODE.venue,
    restricted_to_exits=True,
)
BATCH_OF_AN_EXIT_AND_AN_ENTRY_BEHIND_A_CLOSE_IN_EXIT_ONLY_MODE = Scenario(
    held={D: -1, E: 1, A: 1},
    bookings=(
        closes(D, label=D_CLOSE),
        Batch(orders=(exits(E, 1), market_entry(A, SELL, 3)), after=(D_CLOSE,)),
        market_entry(E, SELL, 1, after=(D_CLOSE,), label=E_ENTRY),
        resting_exit(E, SHORT, 1, reduce_only=REDUCE_ONLY, after=(E_ENTRY,)),
    ),
    venue=VenueOptions(answers={A: Answer.GIVES_UP, E: Answer.FILLS}),
    restricted_to_exits=True,
    end=EndState(shares={A: 1, D: -1}, venue=0),
    sends={E: ((SELL, 1, REDUCE_ONLY, MARKET),)},
)
BATCH_BEHIND_A_CLOSE_IN_EXIT_ONLY_MODE_LISTED_AGAIN = Scenario(
    held=BATCH_OF_AN_EXIT_AND_AN_ENTRY_BEHIND_A_CLOSE_IN_EXIT_ONLY_MODE.held,
    bookings=(
        closes(D, label=D_CLOSE),
        market_entry(E, SELL, 1, after=(D_CLOSE,), label=E_ENTRY),
        Batch(orders=(market_entry(A, SELL, 3), exits(E, 1)), after=(D_CLOSE,)),
        resting_exit(E, SHORT, 1, reduce_only=REDUCE_ONLY, after=(E_ENTRY,)),
    ),
    venue=BATCH_OF_AN_EXIT_AND_AN_ENTRY_BEHIND_A_CLOSE_IN_EXIT_ONLY_MODE.venue,
    restricted_to_exits=True,
    end=BATCH_OF_AN_EXIT_AND_AN_ENTRY_BEHIND_A_CLOSE_IN_EXIT_ONLY_MODE.end,
    sends=BATCH_OF_AN_EXIT_AND_AN_ENTRY_BEHIND_A_CLOSE_IN_EXIT_ONLY_MODE.sends,
)
TRIGGER_EXIT_AWAITED_BESIDE_A_CAPPED_EXIT_WITH_NO_ROOM = Scenario(
    held={E: 2, A: -2},
    bookings=(
        resting_exit(
            A, SHORT, 1, reduce_only=REDUCE_ONLY, label=A_TAKE_PROFIT, kind=TRIGGER
        ),
        exits(A, 1, after=(A_TAKE_PROFIT,)),
        exits(E, 2, reduce_only=REDUCE_ONLY),
    ),
    end=EndState(shares={A: -1, E: 1}, venue=0),
    sends={
        A: ((BUY, 1, PLAIN, MARKET),),
        E: ((SELL, 1, REDUCE_ONLY, MARKET),),
    },
)
TRIGGER_EXIT_AWAITED_BESIDE_A_CAPPED_EXIT_LISTED_AGAIN = Scenario(
    held=TRIGGER_EXIT_AWAITED_BESIDE_A_CAPPED_EXIT_WITH_NO_ROOM.held,
    bookings=(
        resting_exit(
            A, SHORT, 1, reduce_only=REDUCE_ONLY, label=A_TAKE_PROFIT, kind=TRIGGER
        ),
        exits(E, 2, reduce_only=REDUCE_ONLY),
        exits(A, 1, after=(A_TAKE_PROFIT,)),
    ),
    end=TRIGGER_EXIT_AWAITED_BESIDE_A_CAPPED_EXIT_WITH_NO_ROOM.end,
    sends=TRIGGER_EXIT_AWAITED_BESIDE_A_CAPPED_EXIT_WITH_NO_ROOM.sends,
)
TAKE_PROFIT_AHEAD_OF_ITS_PROFILES_EXITS_BESIDE_AN_EXIT_WITH_ROOM = Scenario(
    held={A: -3, E: -3, D: 2, C: 2},
    bookings=(
        resting_exit(A, SHORT, 1, reduce_only=REDUCE_ONLY, after=()),
        exits(A, 1, reduce_only=REDUCE_ONLY),
        exits(A, 1),
        exits(E, 2),
    ),
    end=EndState(
        shares={A: -1, C: 2, D: 2, E: -1},
        venue=2,
        resting=(RestingOrder(A, BUY, 1, price=SHORT_TAKE_PROFIT_PRICE),),
    ),
    sends={
        A: (
            (BUY, 1, REDUCE_ONLY, LIMIT),
            (BUY, 1, REDUCE_ONLY, MARKET),
            (BUY, 1, REDUCE_ONLY, MARKET),
        ),
        E: ((BUY, 2, PLAIN, MARKET),),
    },
)
TAKE_PROFIT_BESIDE_AN_ENTRY_IN_EXIT_ONLY_MODE = Scenario(
    held={A: 2, B: 1, C: -1},
    bookings=(
        resting_exit(A, LONG, 2, reduce_only=REDUCE_ONLY, after=()),
        market_entry(E, SELL, 3, after=()),
    ),
    venue=VenueOptions(answers={E: Answer.FILLS}, no_free_margin=True),
    later_prices=(110.0,),
    restricted_to_exits=True,
    end=EndState(shares={B: 1, C: -1}, venue=0),
    sends={A: ((SELL, 2, REDUCE_ONLY, LIMIT),)},
)
TAKE_PROFIT_AWAITED_BESIDE_AN_ENTRY_IN_EXIT_ONLY_MODE = Scenario(
    held={A: -3, E: 2, D: -1},
    bookings=(
        resting_exit(A, SHORT, 2, reduce_only=REDUCE_ONLY, label=A_TAKE_PROFIT),
        closes(E, after=()),
        market_entry(C, BUY, 1, after=()),
        exits(A, 1, after=(A_TAKE_PROFIT,)),
    ),
    venue=VenueOptions(answers={C: Answer.FILLS}, no_free_margin=True),
    later_prices=(110.0, 90.0),
    restricted_to_exits=True,
    end=EndState(shares={A: -1, D: -1, E: 2}, venue=0),
    sends={A: ((BUY, 2, REDUCE_ONLY, LIMIT), (BUY, 1, REDUCE_ONLY, MARKET))},
)
RESTING_EXITS_AWAITED_BY_EXITS_OF_OTHER_PROFILES = Scenario(
    held={B: 3, D: 1, E: -3, C: -2, A: 1},
    bookings=(
        resting_exit(E, SHORT, 1, reduce_only=REDUCE_ONLY, label=E_TAKE_PROFIT),
        exits(C, 1, after=(E_TAKE_PROFIT,)),
        resting_exit(
            A, LONG, 1, reduce_only=REDUCE_ONLY, label=A_TAKE_PROFIT, kind=TRIGGER
        ),
        exits(B, 2),
        resting_exit(E, SHORT, 2, reduce_only=REDUCE_ONLY, after=(A_TAKE_PROFIT,)),
    ),
    venue=VenueOptions(no_free_margin=True),
    later_prices=(90.0,),
    unreported=2,
)
RESTING_EXITS_AWAITED_BY_EXITS_OF_OTHER_PROFILES_LISTED_AGAIN = Scenario(
    held=RESTING_EXITS_AWAITED_BY_EXITS_OF_OTHER_PROFILES.held,
    bookings=(
        resting_exit(E, SHORT, 1, reduce_only=REDUCE_ONLY, label=E_TAKE_PROFIT),
        resting_exit(
            A, LONG, 1, reduce_only=REDUCE_ONLY, label=A_TAKE_PROFIT, kind=TRIGGER
        ),
        exits(C, 1, after=(E_TAKE_PROFIT,)),
        exits(B, 2),
        resting_exit(E, SHORT, 2, reduce_only=REDUCE_ONLY, after=(A_TAKE_PROFIT,)),
    ),
    venue=RESTING_EXITS_AWAITED_BY_EXITS_OF_OTHER_PROFILES.venue,
    later_prices=RESTING_EXITS_AWAITED_BY_EXITS_OF_OTHER_PROFILES.later_prices,
    unreported=2,
)
ENTRY_IN_EXIT_ONLY_MODE_BESIDE_TRIGGER_EXITS_AND_AN_EXIT_OF_A_LATER_LANE = Scenario(
    held={E: 3, A: 3, C: -2, B: 2},
    bookings=(
        resting_exit(A, LONG, 3, reduce_only=REDUCE_ONLY, kind=TRIGGER),
        exits(B, 1, reduce_only=REDUCE_ONLY),
        market_entry(C, SELL, 1),
        resting_exit(E, LONG, 2, reduce_only=REDUCE_ONLY, after=(), kind=TRIGGER),
    ),
    venue=VenueOptions(answers={C: FillsPart(quantity=0.5)}, no_free_margin=True),
    later_prices=(110.0,),
    restricted_to_exits=True,
    end=EndState(shares={B: 1, C: -2, E: 1}, venue=0),
)
TRIGGER_EXITS_IN_ONE_BATCH_BESIDE_A_PLAIN_EXIT = Scenario(
    held={A: 1, B: -1, D: 1},
    bookings=(
        Batch(
            orders=(
                resting_exit(A, LONG, 1, reduce_only=REDUCE_ONLY, kind=TRIGGER),
                resting_exit(D, LONG, 1, reduce_only=REDUCE_ONLY, kind=TRIGGER),
                exits(B, 1),
            ),
            after=(),
        ),
    ),
    venue=VenueOptions(no_free_margin=True),
    later_prices=(110.0,),
)
TRIGGER_AND_LIMIT_EXITS_OF_TWO_PROFILES = Scenario(
    held={D: 2, E: 1, C: -1},
    bookings=(
        resting_exit(E, LONG, 1, reduce_only=REDUCE_ONLY, after=(), kind=TRIGGER),
        resting_exit(D, LONG, 2, reduce_only=REDUCE_ONLY, label=D_TAKE_PROFIT),
        exits(C, 1, reduce_only=REDUCE_ONLY, after=(D_TAKE_PROFIT,)),
    ),
    later_prices=(110.0, 90.0),
)
TRIGGER_AND_LIMIT_EXITS_OF_TWO_PROFILES_LISTED_AGAIN = Scenario(
    held=TRIGGER_AND_LIMIT_EXITS_OF_TWO_PROFILES.held,
    bookings=(
        resting_exit(D, LONG, 2, reduce_only=REDUCE_ONLY, label=D_TAKE_PROFIT),
        resting_exit(E, LONG, 1, reduce_only=REDUCE_ONLY, after=(), kind=TRIGGER),
        exits(C, 1, reduce_only=REDUCE_ONLY, after=(D_TAKE_PROFIT,)),
    ),
    later_prices=TRIGGER_AND_LIMIT_EXITS_OF_TWO_PROFILES.later_prices,
)
ENTRY_IN_EXIT_ONLY_MODE_AWAITED_BY_A_HOLDERS_EXIT = Scenario(
    held={E: 3},
    bookings=(
        market_entry(A, SELL, 2, label=A_ENTRY),
        exits(E, 2, reduce_only=REDUCE_ONLY, after=(A_ENTRY,)),
    ),
    venue=VenueOptions(answers={A: Answer.FILLS}),
    restricted_to_exits=True,
    end=EndState(shares={A: -1, E: 1}, venue=0),
    sends={
        A: ((SELL, 1, REDUCE_ONLY, MARKET),),
        E: ((SELL, 2, REDUCE_ONLY, MARKET),),
    },
)
TRIGGER_EXIT_SENT_BEFORE_THE_EXITS_GIVING_IT_ROOM = Scenario(
    held={A: 2, C: -1, D: 1, B: -2, E: 2},
    bookings=(
        resting_exit(
            C, SHORT, 1, reduce_only=REDUCE_ONLY, label=C_TAKE_PROFIT, kind=TRIGGER
        ),
        exits(E, 2, after=(C_TAKE_PROFIT,)),
        exits(D, 1, reduce_only=REDUCE_ONLY, after=()),
    ),
    later_prices=(110.0, 90.0),
    end=EndState(shares={A: 2, B: -2, C: -1}, venue=-1),
    sends={
        D: ((SELL, 1, REDUCE_ONLY, MARKET),),
        E: ((SELL, 1, REDUCE_ONLY, MARKET), (SELL, 1, PLAIN, MARKET)),
    },
)
TRIGGER_EXIT_SENT_BEFORE_THE_EXITS_GIVING_IT_ROOM_LISTED_AGAIN = Scenario(
    held=TRIGGER_EXIT_SENT_BEFORE_THE_EXITS_GIVING_IT_ROOM.held,
    bookings=(
        exits(D, 1, reduce_only=REDUCE_ONLY, after=()),
        resting_exit(
            C, SHORT, 1, reduce_only=REDUCE_ONLY, label=C_TAKE_PROFIT, kind=TRIGGER
        ),
        exits(E, 2, after=(C_TAKE_PROFIT,)),
    ),
    later_prices=TRIGGER_EXIT_SENT_BEFORE_THE_EXITS_GIVING_IT_ROOM.later_prices,
    end=TRIGGER_EXIT_SENT_BEFORE_THE_EXITS_GIVING_IT_ROOM.end,
    sends=TRIGGER_EXIT_SENT_BEFORE_THE_EXITS_GIVING_IT_ROOM.sends,
)
ENTRY_BOOKED_AFTER_A_CLOSE_OF_A_SHARE = Scenario(
    held={A: 2},
    bookings=(
        market_entry(B, BUY, 3),
        closes_position(A, 0.5),
        market_entry(C, SELL, 3, after=()),
    ),
    venue=VenueOptions(answers={B: Answer.REFUSED}),
    end=EndState(shares={A: 1, C: -3}, venue=-2),
    precedences=((A, C),),
)
ENTRY_BOOKED_AFTER_A_CLOSE_WAITING_ON_AN_ENTRY = Scenario(
    held={C: 2},
    bookings=(
        market_entry(B, BUY, 3, label=B_ENTRY),
        replace(closes_position(C, 0.5), after=(B_ENTRY,)),
        market_entry(A, SELL, 3, after=()),
    ),
    venue=VenueOptions(answers={B: Answer.REFUSED}),
    end=EndState(shares={A: -3, C: 1}, venue=-2),
    precedences=((C, A),),
)
EXIT_SIZED_AFTER_A_CLOSE_OF_A_SHARE_BESIDE_AN_ENTRY_RESENT = Scenario(
    held={C: -1, B: 1, A: 2, E: -2},
    bookings=(
        exits(B, 1),
        closes_position(E, 0.5),
        exits(C, 1),
        Batch(
            orders=(market_entry(E, BUY, 3), exits(A, 2, reduce_only=REDUCE_ONLY)),
            after=(),
        ),
        market_entry(E, SELL, 3),
    ),
    venue=VenueOptions(answers={E: Answer.GIVES_UP}),
)
EXIT_AFTER_A_WHOLE_CLOSE_RESENT = Scenario(
    held={D: -1, B: -2},
    bookings=(
        closes_position(D, 1.0, label=D_CLOSE),
        exits(B, 2, reduce_only=REDUCE_ONLY, after=(D_CLOSE,)),
    ),
    venue=VenueOptions(answers={D: Answer.GIVES_UP}),
)
EXIT_AFTER_A_CLOSE_RESENT_ONCE_THE_POSITION_IS_GONE = Scenario(
    held={D: -1, B: -2},
    bookings=(
        market_entry(B, BUY, 3, label=FIRST_ENTRY),
        resting_exit(B, LONG, 2, reduce_only=REDUCE_ONLY, after=(FIRST_ENTRY,)),
        exits(B, 2, after=()),
        closes_position(D, 1.0, label=D_CLOSE),
        market_entry(D, SELL, 2, after=(D_CLOSE,), label=D_ENTRY),
        market_entry(A, SELL, 2, after=(D_ENTRY,)),
    ),
    venue=VenueOptions(
        answers={A: Answer.GIVES_UP, B: Answer.FILLS, D: Answer.GIVES_UP},
        no_free_margin=True,
    ),
)
TAKE_PROFIT_AWAITED_BESIDE_AN_EXIT_GIVING_IT_ROOM = Scenario(
    held={B: -1, C: -2, D: 2, E: 2},
    bookings=(
        exits(C, 1),
        resting_exit(E, LONG, 2, reduce_only=REDUCE_ONLY, label=E_TAKE_PROFIT),
        exits(B, 1, after=(E_TAKE_PROFIT,)),
    ),
    end=EndState(shares={C: -1, D: 2}, venue=1),
    sends={
        B: ((BUY, 1, PLAIN, MARKET),),
        C: ((BUY, 1, PLAIN, MARKET),),
        E: ((SELL, 2, REDUCE_ONLY, LIMIT),),
    },
    later_prices=(110.0, 90.0),
)
TRIGGER_EXITS_AWAITED_BY_A_CLOSE_AND_BY_AN_EXIT = Scenario(
    held={B: 3, D: -2, C: -1},
    bookings=(
        resting_exit(
            C,
            SHORT,
            1,
            reduce_only=REDUCE_ONLY,
            after=(),
            label=C_TRIGGER,
            kind=TRIGGER,
        ),
        closes(B, after=(C_TRIGGER,)),
        resting_exit(
            D,
            SHORT,
            1,
            reduce_only=REDUCE_ONLY,
            after=(),
            label=D_TRIGGER,
            kind=TRIGGER,
        ),
        exits(D, 1, reduce_only=REDUCE_ONLY, after=(D_TRIGGER,)),
    ),
    end=EndState(shares={C: -1}, venue=-1),
    later_prices=(110.0, 90.0),
)
BATCH_OF_A_CLOSE_AND_A_TRIGGER_EXIT_AWAITED_BY_AN_EXIT = Scenario(
    held={C: -2, D: 3, A: -1},
    bookings=(
        Batch(
            orders=(
                closes(C),
                resting_exit(D, LONG, 2, reduce_only=REDUCE_ONLY, kind=TRIGGER),
            ),
            label=CLOSE_AND_TRIGGER,
        ),
        exits(A, 1, after=(CLOSE_AND_TRIGGER,)),
    ),
    end=EndState(shares={D: 1}, venue=1),
    later_prices=(110.0, 90.0),
)
TAKE_PROFIT_BESIDE_ITS_PROFILES_ENTRIES_AND_ANOTHERS_CAPPED_EXIT = Scenario(
    held={A: 1, B: -1},
    bookings=(
        resting_exit(A, LONG, 1, reduce_only=REDUCE_ONLY),
        market_entry(A, SELL, 2, label=A_ENTRY),
        exits(B, 1, reduce_only=REDUCE_ONLY, after=()),
        resting_exit(A, SHORT, 1, reduce_only=REDUCE_ONLY, after=(A_ENTRY,)),
        market_entry(A, BUY, 3, after=()),
    ),
    end=EndState(shares={A: 1}, venue=1),
    venue=VenueOptions(answers={A: FillsPart(quantity=1.0)}),
)
TRIGGER_EXIT_AWAITED_BESIDE_A_CLOSE_GIVING_IT_ROOM = Scenario(
    held={D: -1, B: 1, A: -2, C: 1},
    bookings=(
        resting_exit(
            A, SHORT, 2, reduce_only=REDUCE_ONLY, label=A_TAKE_PROFIT, kind=TRIGGER
        ),
        exits(D, 1, reduce_only=REDUCE_ONLY, after=()),
        exits(B, 1, after=(A_TAKE_PROFIT,)),
        closes(C),
    ),
    end=EndState(shares={}, venue=0),
    later_prices=(90.0,),
)
EXITS_BESIDE_A_TAKE_PROFIT_BOOKED_AFTER_ITS_ENTRY = Scenario(
    held={B: -3, D: 3},
    bookings=(
        exits(D, 2, after=()),
        market_entry(B, BUY, 2, label=B_ENTRY),
        resting_exit(B, LONG, 1, reduce_only=REDUCE_ONLY, after=(B_ENTRY,)),
        exits(B, 1, label=B_EXIT),
        exits(B, 1, reduce_only=REDUCE_ONLY, after=(B_EXIT,)),
    ),
    end=EndState(shares={B: 1, D: 1}, venue=2, resting=(RestingOrder(B, SELL, 1),)),
    venue=VenueOptions(answers={B: Answer.FILLS}),
)
CAPPED_EXIT_BESIDE_A_TAKE_PROFIT_BOOKED_AFTER_AN_ENTRY_GIVING_UP = Scenario(
    held={C: -1, E: 3, D: -3},
    bookings=(
        market_entry(D, BUY, 2),
        closes(E, after=()),
        exits(C, 1, after=()),
        market_entry(D, BUY, 3, label=D_ENTRY),
        resting_exit(D, LONG, 1, reduce_only=REDUCE_ONLY, after=(D_ENTRY,)),
        exits(D, 2, reduce_only=REDUCE_ONLY),
    ),
    end=EndState(shares={D: 4}, venue=4, resting=(RestingOrder(D, SELL, 1),)),
    venue=VenueOptions(answers={D: Answer.GIVES_UP}),
)
EXIT_BESIDE_A_TAKE_PROFIT_BOOKED_AFTER_AN_ENTRY_WHOSE_FILL_IS_UNREAD = Scenario(
    held={D: -1, B: 3, A: -1, E: 1, C: -2},
    bookings=(
        market_entry(E, SELL, 2, label=E_ENTRY),
        resting_exit(E, SHORT, 1, reduce_only=REDUCE_ONLY, after=(E_ENTRY,)),
        Batch(
            orders=(
                exits(B, 1, reduce_only=REDUCE_ONLY),
                exits(D, 1, reduce_only=REDUCE_ONLY),
                exits(C, 1, reduce_only=REDUCE_ONLY),
            )
        ),
        Batch(orders=(exits(E, 1), exits(A, 1))),
    ),
    end=EndState(shares={B: 2, C: -1, D: -1, E: -2}, venue=0),
    venue=VenueOptions(answers={E: Answer.READS_NO_FILL}),
    later_prices=(90.0,),
    unreported=2,
)
EXIT_OF_THE_SHORT_BEHIND_AN_ENTRY_AND_ITS_TAKE_PROFIT_OF_THE_LONG = Scenario(
    held={A: -1},
    bookings=(
        market_entry(A, BUY, 2),
        resting_exit(A, LONG, 2, reduce_only=REDUCE_ONLY),
        exits(A, 1, reduce_only=REDUCE_ONLY),
    ),
    end=EndState(shares={A: 2}, venue=2, resting=(RestingOrder(A, SELL, 2),)),
    venue=VenueOptions(answers={A: Answer.GIVES_UP}),
)
EXITS_OF_THE_SHORT_AROUND_AN_ENTRY_AND_ITS_TAKE_PROFIT_OF_THE_LONG = Scenario(
    held={E: -2},
    bookings=(
        exits(E, 1),
        market_entry(D, BUY, 2),
        market_entry(E, BUY, 2),
        resting_exit(E, LONG, 1, reduce_only=REDUCE_ONLY),
        exits(E, 1, reduce_only=REDUCE_ONLY),
    ),
    end=EndState(shares={E: 2}, venue=2, resting=(RestingOrder(E, SELL, 1),)),
    venue=VenueOptions(answers={E: Answer.FILLS, D: Answer.REFUSED}),
)
TRIGGER_EXIT_BESIDE_THE_ENTRIES_GIVING_IT_ROOM_PAST_THE_BUDGET = Scenario(
    held={B: 1, A: -2, E: -1, C: 2},
    bookings=(
        market_entry(E, BUY, 1),
        resting_exit(E, LONG, 1, reduce_only=REDUCE_ONLY, after=()),
        market_entry(E, BUY, 3, label=E_ENTRY),
        resting_exit(E, LONG, 2, reduce_only=REDUCE_ONLY, after=(E_ENTRY,)),
        resting_exit(B, LONG, 1, kind=TRIGGER, reduce_only=REDUCE_ONLY),
        market_entry(E, BUY, 3, after=()),
        market_entry(A, BUY, 1, after=(E_ENTRY,)),
    ),
    end=EndState(shares={A: -1, C: 2, E: 3}, venue=4),
    later_prices=(110.0, 90.0),
)
TRIGGER_EXIT_BESIDE_THE_ENTRIES_GIVING_IT_ROOM_PAST_THE_BOUND = replace(
    TRIGGER_EXIT_BESIDE_THE_ENTRIES_GIVING_IT_ROOM_PAST_THE_BUDGET,
    bookings=(
        *TRIGGER_EXIT_BESIDE_THE_ENTRIES_GIVING_IT_ROOM_PAST_THE_BUDGET.bookings,
        *(
            market_entry(D, BUY if turn % 2 else SELL, 1, after=(E_ENTRY,), symbol=ETH)
            for turn in range(ENTRIES_PAST_THE_BOUND)
        ),
    ),
)
RESTING_EXIT_BESIDE_THE_PLAIN_PART_GIVING_IT_ROOM_PAST_THE_BUDGET = Scenario(
    held={C: -2, E: -3, D: 2, A: 2},
    bookings=(
        Batch(
            orders=(market_entry(D, BUY, 1), exits(C, 2, reduce_only=REDUCE_ONLY)),
            label=ENTRY_AND_EXIT,
        ),
        market_entry(D, BUY, 2, label=D_ENTRY),
        resting_exit(D, LONG, 1, reduce_only=REDUCE_ONLY, after=(D_ENTRY,)),
        market_entry(D, BUY, 1, after=(ENTRY_AND_EXIT,), label=D_LAST_ENTRY),
        exits(E, 3),
        resting_exit(A, LONG, 2, reduce_only=REDUCE_ONLY),
        resting_exit(D, LONG, 1, reduce_only=REDUCE_ONLY, after=(D_LAST_ENTRY,)),
    ),
    end=EndState(shares={C: -1, D: 1.5}, venue=0.5),
    venue=VenueOptions(answers={D: FillsPart(0.5)}),
    later_prices=(110.0,),
)
CAPPED_EXIT_BESIDE_A_RESTING_EXIT_AND_AN_ENTRY_GIVING_IT_ROOM_PAST_THE_BOUND = Scenario(
    held={A: -1, B: 2},
    bookings=(
        exits(A, 1, reduce_only=REDUCE_ONLY),
        resting_exit(B, LONG, 1, reduce_only=REDUCE_ONLY, label=B_TAKE_PROFIT),
        market_entry(C, SELL, 2, after=(B_TAKE_PROFIT,)),
        *(
            market_entry(
                E, BUY if turn % 2 else SELL, 1, after=(B_TAKE_PROFIT,), symbol=ETH
            )
            for turn in range(ENTRIES_PAST_THE_BOUND)
        ),
    ),
    end=EndState(shares={B: 2, C: -2}, venue=0, resting=(RestingOrder(B, SELL, 1),)),
)
TAKE_PROFIT_BOOKED_WITHOUT_AFTER_BEHIND_A_CLOSE_AHEAD_OF_ITS_PROFILES_EXIT = Scenario(
    held={A: 1, C: 1},
    bookings=(
        closes_position(C, HALF),
        resting_exit(A, LONG, 1, reduce_only=REDUCE_ONLY),
        exits(A, 1),
    ),
)
TAKE_PROFIT_BOOKED_WITHOUT_AFTER_AHEAD_OF_ITS_PROFILES_EXIT = Scenario(
    held={A: 1},
    bookings=(
        market_entry(B, BUY, 1, label=B_ENTRY, symbol=ETH),
        resting_exit(A, LONG, 1, reduce_only=REDUCE_ONLY),
        exits(A, 1),
    ),
)
TAKE_PROFIT_BOOKED_AFTER_NOTHING_AHEAD_OF_ITS_PROFILES_EXIT = replace(
    TAKE_PROFIT_BOOKED_WITHOUT_AFTER_AHEAD_OF_ITS_PROFILES_EXIT,
    bookings=(
        market_entry(B, BUY, 1, label=B_ENTRY, symbol=ETH),
        resting_exit(A, LONG, 1, reduce_only=REDUCE_ONLY, after=()),
        exits(A, 1),
    ),
)
TAKE_PROFIT_BOOKED_AFTER_AN_ORDER_AHEAD_OF_ITS_PROFILES_EXIT = replace(
    TAKE_PROFIT_BOOKED_WITHOUT_AFTER_AHEAD_OF_ITS_PROFILES_EXIT,
    bookings=(
        market_entry(B, BUY, 1, label=B_ENTRY, symbol=ETH),
        resting_exit(A, LONG, 1, reduce_only=REDUCE_ONLY, after=(B_ENTRY,)),
        exits(A, 1),
    ),
)
CAPPED_EXIT_BEHIND_AN_ENTRY_WHOSE_FILL_IN_PART_IS_UNREAD = Scenario(
    held={A: 1},
    bookings=(
        market_entry(B, SELL, 1, label=B_ENTRY),
        exits(A, 1, reduce_only=REDUCE_ONLY, after=(B_ENTRY,)),
    ),
    end=EndState(shares={A: 0.5, B: -0.5}, venue=0),
    venue=VenueOptions(answers={B: FillsPart(quantity=0.5, readable=False)}),
)
CAPPED_EXIT_BEHIND_AN_UNREAD_FILL_ON_A_POSITION_NO_READ_ANSWERS = replace(
    CAPPED_EXIT_BEHIND_AN_ENTRY_WHOSE_FILL_IN_PART_IS_UNREAD,
    end=EndState(shares={A: 1, B: -0.5}, venue=0.5),
    venue=VenueOptions(
        answers={B: FillsPart(quantity=0.5, readable=False)},
        position_reads_time_out=True,
    ),
)
PLAIN_EXIT_BEHIND_A_REDUCE_ONLY_PIECE_FILLED_IN_PART = Scenario(
    held={D: 1, E: 1, B: -2},
    bookings=(
        market_entry(D, BUY, 3),
        resting_exit(D, LONG, 2, reduce_only=REDUCE_ONLY, label=D_TAKE_PROFIT),
        replace(closes_position(B, 1.0), after=()),
        exits(D, 1, reduce_only=REDUCE_ONLY),
        exits(E, 1),
        market_entry(D, BUY, 2),
        market_entry(D, SELL, 1, after=(D_TAKE_PROFIT,)),
    ),
    end=EndState(
        shares={B: -2, D: 1}, venue=-1, resting=(RestingOrder(D, SELL, HALF),)
    ),
    venue=VenueOptions(answers={D: FillsPart(quantity=0.5)}),
)
CAPPED_EXIT_BEHIND_A_PIECE_FILLED_IN_PART_AND_A_CLOSE_OF_A_SHARE = Scenario(
    held={D: 2, A: -2, C: 1, E: -3},
    bookings=(
        market_entry(E, BUY, 1),
        exits(E, 2, after=()),
        closes_position(A, HALF),
        market_entry(E, SELL, 1, after=()),
        closes(D),
        exits(C, 1),
    ),
    end=EndState(shares={A: -1.25, C: 1, D: 2, E: -2.5}, venue=-0.75),
    venue=VenueOptions(answers={E: FillsPart(quantity=0.5)}, no_free_margin=True),
)
RESTING_EXIT_BEHIND_A_PIECE_FILLED_IN_PART_IN_EXIT_ONLY_MODE = Scenario(
    held={B: -1, D: 2},
    bookings=(
        market_entry(B, SELL, 1, label=B_ENTRY),
        closes_position(D, HALF, label=D_CLOSE),
        resting_exit(B, SHORT, 1, reduce_only=REDUCE_ONLY, after=(B_ENTRY,)),
        exits(B, 1, after=(D_CLOSE,)),
    ),
    end=EndState(shares={B: -1.5, D: 1.75}, venue=0.25),
    venue=VenueOptions(answers={B: FillsPart(quantity=0.5)}, no_free_margin=True),
    restricted_to_exits=True,
)
EXITS_BEHIND_A_PIECE_FILLED_IN_PART_AND_A_WHOLE_CLOSE = Scenario(
    held={D: 3, B: -1, E: -1},
    bookings=(
        closes(B, after=()),
        market_entry(D, SELL, 1, after=()),
        resting_exit(D, SHORT, 1, reduce_only=REDUCE_ONLY),
        exits(D, 1),
        closes_position(E, 1.0),
    ),
    venue=VenueOptions(answers={D: FillsPart(quantity=0.5)}),
    later_prices=(110.0, 90.0),
)
TRIGGER_EXIT_BESIDE_ITS_PROFILES_EXIT_AND_A_REFUSED_ENTRY = Scenario(
    held={E: 2, D: -2, C: -2},
    bookings=(
        resting_exit(D, SHORT, 1, reduce_only=REDUCE_ONLY, kind=TRIGGER),
        closes(C, after=()),
        exits(D, 1, reduce_only=REDUCE_ONLY),
        market_entry(A, BUY, 3, label=A_ENTRY),
        resting_exit(A, LONG, 1, reduce_only=REDUCE_ONLY, after=(A_ENTRY,)),
    ),
    end=EndState(
        shares={A: -1, D: -1, E: 2},
        venue=0,
        resting=(RestingOrder(D, BUY, 1, kind=TRIGGER, price=90.0),),
    ),
    venue=VenueOptions(answers={A: Answer.REFUSED}),
    later_prices=(110.0,),
)
TWO_TAKE_PROFITS_BESIDE_A_CAPPED_EXIT_AND_AN_ENTRY = Scenario(
    held={A: 1, C: 1, B: -1},
    bookings=(
        resting_exit(C, LONG, 1),
        resting_exit(A, LONG, 1),
        exits(B, 1, reduce_only=REDUCE_ONLY),
        market_entry(D, BUY, 1, after=()),
    ),
    later_prices=(110.0,),
)
BATCH_OF_AN_ENTRY_AND_AN_EXIT_AWAITED_IN_EXIT_ONLY_MODE = Scenario(
    held={B: 1, E: 1, C: 1, D: -1},
    bookings=(
        Batch(
            orders=(market_entry(B, SELL, 1), exits(E, 1, reduce_only=REDUCE_ONLY)),
            label=ENTRY_AND_EXIT,
        ),
        exits(C, 1, reduce_only=REDUCE_ONLY, after=(ENTRY_AND_EXIT,)),
    ),
    restricted_to_exits=True,
)
BATCH_OF_A_CLOSE_AND_A_TRIGGER_EXIT_LISTED_AGAIN = replace(
    BATCH_OF_A_CLOSE_AND_A_TRIGGER_EXIT_AWAITED_BY_AN_EXIT,
    bookings=(
        Batch(
            orders=(
                resting_exit(D, LONG, 2, reduce_only=REDUCE_ONLY, kind=TRIGGER),
                closes(C),
            ),
            label=CLOSE_AND_TRIGGER,
        ),
        exits(A, 1, after=(CLOSE_AND_TRIGGER,)),
    ),
)
TAKE_PROFIT_OF_AN_ENTRY_BOOKED_AFTER_A_WHOLE_CLOSE_RESENT = Scenario(
    held={D: -1},
    bookings=(
        closes_position(D, 1.0, label=D_CLOSE),
        market_entry(B, BUY, 1, after=(D_CLOSE,), label=B_ENTRY),
        resting_exit(B, LONG, 1, reduce_only=REDUCE_ONLY, after=(B_ENTRY,)),
    ),
    venue=VenueOptions(answers={D: Answer.GIVES_UP}),
    later_prices=(110.0,),
    end=EndState(shares={}, venue=0),
)
ENTRIES_FILLED_IN_PART_ON_BOTH_SIDES_OF_TWO_CAPPED_EXITS = Scenario(
    held={E: 1, B: -1},
    bookings=(
        market_entry(A, SELL, 1, label=A_ENTRY),
        resting_exit(
            A, PositionSide.SHORT, 1, reduce_only=REDUCE_ONLY, after=(A_ENTRY,)
        ),
        exits(E, 1, reduce_only=REDUCE_ONLY, after=(A_ENTRY,)),
        market_entry(A, SELL, 1),
        exits(B, 1, reduce_only=REDUCE_ONLY),
        market_entry(A, BUY, 1),
    ),
    venue=VenueOptions(answers={A: FillsPart(quantity=0.5)}),
    end=EndState(shares={A: -0.5, E: 0.5}, venue=0),
)

BACKTEST = "backtest"
LIVE = "live cycles judged in arrival order"
LIVE_IN_REVERSE = "live cycles judged in reverse"
RUNNERS = {
    BACKTEST: run_in_backtest,
    LIVE: run_in_live_cycles,
    LIVE_IN_REVERSE: partial(run_in_live_cycles, judging=Judging.IN_REVERSE),
}
LIVE_RUNNERS = (LIVE, LIVE_IN_REVERSE)


def _each_runner(
    scenario: Scenario, name: str, runners: tuple[str, ...] = tuple(RUNNERS)
) -> list[ParameterSet]:
    return [
        pytest.param(scenario, RUNNERS[runner], id=f"{name}, {runner}")
        for runner in runners
    ]


def _in_each_listing(
    scenario: Scenario, name: str, *listings: tuple[int, ...]
) -> list[ParameterSet]:
    listed = [
        replace(scenario, bookings=tuple(scenario.bookings[at] for at in listing))
        for listing in listings
    ]
    return list(
        chain.from_iterable(
            _each_runner(each, f"{name}, listing {at}")
            for at, each in enumerate((scenario, *listed))
        )
    )


def _in_every_listing_of_profiles(scenario: Scenario, name: str) -> list[ParameterSet]:
    listed = [
        each
        for each in reorderings(scenario)
        if _keeps_each_profiles_order(scenario.bookings, each.bookings)
    ]
    return list(
        chain.from_iterable(
            _each_runner(each, f"{name}, listing {at}")
            for at, each in enumerate((scenario, *listed))
        )
    )


def _keeps_each_profiles_order(
    booked: tuple[Booked, ...], listed: tuple[Booked, ...]
) -> bool:
    origins = [_origin(booked, each) for each in listed]
    labels: set[str] = set()
    for each in listed:
        if not set(each.after or ()) <= labels:
            return False
        labels.update(_labels_of(each))
    return all(
        _in_order([at for at in origins if tag in _tags_of(booked[at])])
        for tag in PROFILE_TAGS
    )


def _origin(booked: tuple[Booked, ...], listed: Booked) -> int:
    key = _members_key(listed)
    return next(at for at, each in enumerate(booked) if _members_key(each) == key)


def _members_key(booked: Booked) -> tuple[str, ...]:
    if isinstance(booked, Batch):
        return tuple(sorted(map(repr, booked.orders)))
    return (repr(booked),)


def _tags_of(booked: Booked) -> set[str]:
    if isinstance(booked, Batch):
        return {member.tag for member in booked.orders}
    return {booked.tag}


def _labels_of(booked: Booked) -> list[str]:
    labels = [booked.label] if booked.label else []
    if isinstance(booked, Batch):
        labels.extend(member.label for member in booked.orders if member.label)
    return labels


def _in_order(origins: list[int]) -> bool:
    return origins == sorted(origins)


def _listed_again(
    scenario: Scenario, listed: Scenario, name: str, runners: tuple[str, ...]
) -> list[ParameterSet]:
    return [
        pytest.param(scenario, listed, RUNNERS[runner], id=f"{name}, {runner}")
        for runner in runners
    ]


@pytest.mark.parametrize(
    ("scenario", "run"),
    [
        *_each_runner(
            TAKE_PROFIT_OF_AN_ENTRY_BOOKED_AFTER_A_WHOLE_CLOSE_RESENT,
            "the take-profit of an entry booked after a whole close resent",
        ),
        *_each_runner(
            ENTRIES_FILLED_IN_PART_ON_BOTH_SIDES_OF_TWO_CAPPED_EXITS,
            "entries filled in part on both sides of two capped exits",
        ),
        *_each_runner(
            ENTRY_IN_EXIT_ONLY_MODE_BESIDE_A_HOLDERS_EXIT,
            "an entry in exit-only mode beside a holder's exit",
            LIVE_RUNNERS,
        ),
        *_each_runner(
            ENTRY_IN_EXIT_ONLY_MODE_WHOSE_FILL_IS_UNREAD_BESIDE_A_HOLDERS_EXIT,
            "an entry in exit-only mode whose fill is unread beside a holder's exit",
            LIVE_RUNNERS,
        ),
        *_each_runner(
            CAPPED_EXIT_GIVEN_ROOM_BY_A_PLAIN_EXIT_WAITING_ON_ANOTHER,
            "a capped exit given room by a plain exit waiting on another",
        ),
        *_each_runner(
            EXIT_BESIDE_A_PROFILES_EXIT_WAITING_ON_ITS_TWIN,
            "an exit beside a profile's exit waiting on its twin",
        ),
        *_each_runner(
            ENTRY_OF_A_HOLDER_BESIDE_A_CAPPED_EXIT_ON_ITS_OTHER_SIDE,
            "a holder's entry beside a capped exit on its other side",
        ),
        *_each_runner(
            EXITS_WAITING_ON_ONE_BESIDE_AN_EARLIER_TAG,
            "exits waiting on one beside an earlier tag",
        ),
        *_each_runner(
            CAPPED_EXIT_BESIDE_ENTRIES_FILLED_IN_PART,
            "a capped exit beside entries filled in part",
        ),
        *_each_runner(
            HOLDERS_EXIT_BOOKED_AFTER_AN_ENTRY_IN_EXIT_ONLY_MODE,
            "a holder's exit booked after an entry in exit-only mode",
            LIVE_RUNNERS,
        ),
        *_each_runner(
            ENTRY_IN_EXIT_ONLY_MODE_AWAITED_BY_A_HOLDERS_EXIT,
            "an entry in exit-only mode awaited by a holder's exit",
            LIVE_RUNNERS,
        ),
        *_each_runner(
            ENTRY_BOOKED_AFTER_A_CLOSE_OF_A_SHARE,
            "an entry booked after a close of a share",
        ),
        *_each_runner(
            TRIGGER_EXIT_AWAITED_BESIDE_A_CAPPED_EXIT_WITH_NO_ROOM,
            "a trigger exit awaited beside a capped exit with no room",
        ),
        *_each_runner(
            TRIGGER_EXIT_AWAITED_BESIDE_A_CAPPED_EXIT_LISTED_AGAIN,
            "a trigger exit awaited beside a capped exit, listed again",
        ),
        *_each_runner(
            TAKE_PROFIT_AHEAD_OF_ITS_PROFILES_EXITS_BESIDE_AN_EXIT_WITH_ROOM,
            "a take-profit ahead of its profile's exits beside an exit with room",
        ),
        *_each_runner(
            ENTRY_IN_EXIT_ONLY_MODE_BESIDE_TRIGGER_EXITS_AND_AN_EXIT_OF_A_LATER_LANE,
            "an entry in exit-only mode beside trigger exits and an exit of a later lane",
            LIVE_RUNNERS,
        ),
        *_each_runner(
            TAKE_PROFIT_BESIDE_AN_ENTRY_IN_EXIT_ONLY_MODE,
            "a take-profit beside an entry in exit-only mode",
            LIVE_RUNNERS,
        ),
        *_each_runner(
            TAKE_PROFIT_AWAITED_BESIDE_AN_ENTRY_IN_EXIT_ONLY_MODE,
            "a take-profit awaited beside an entry in exit-only mode",
            LIVE_RUNNERS,
        ),
        *_each_runner(
            ENTRY_BOOKED_AFTER_A_CLOSE_WAITING_ON_AN_ENTRY,
            "an entry booked after a close waiting on an entry",
        ),
        *_in_each_listing(
            TAKE_PROFIT_AWAITED_BESIDE_AN_EXIT_GIVING_IT_ROOM,
            "a take-profit awaited beside an exit giving it room",
            (1, 0, 2),
            (1, 2, 0),
        ),
        *_in_each_listing(
            TRIGGER_EXITS_AWAITED_BY_A_CLOSE_AND_BY_AN_EXIT,
            "trigger exits awaited by a close and by an exit",
            (0, 2, 1, 3),
            (0, 2, 3, 1),
            (2, 0, 1, 3),
            (2, 0, 3, 1),
            (2, 3, 0, 1),
        ),
        *_in_each_listing(
            BATCH_OF_A_CLOSE_AND_A_TRIGGER_EXIT_AWAITED_BY_AN_EXIT,
            "a batch of a close and a trigger exit awaited by an exit",
        ),
        *_in_each_listing(
            BATCH_OF_A_CLOSE_AND_A_TRIGGER_EXIT_LISTED_AGAIN,
            "a batch of a close and a trigger exit, listed again",
        ),
        *_in_each_listing(
            TAKE_PROFIT_BESIDE_ITS_PROFILES_ENTRIES_AND_ANOTHERS_CAPPED_EXIT,
            "a take-profit beside its profile's entries and another's capped exit",
            (2, 0, 1, 3, 4),
            (0, 2, 1, 3, 4),
            (0, 1, 3, 2, 4),
            (0, 1, 3, 4, 2),
        ),
        *_each_runner(
            TRIGGER_EXIT_BESIDE_ITS_PROFILES_EXIT_AND_A_REFUSED_ENTRY,
            "a trigger exit beside its profile's exit and a refused entry",
        ),
        *_each_runner(
            PLAIN_EXIT_BEHIND_A_REDUCE_ONLY_PIECE_FILLED_IN_PART,
            "a plain exit behind a reduce-only piece filled in part",
        ),
        *_each_runner(
            CAPPED_EXIT_BEHIND_A_PIECE_FILLED_IN_PART_AND_A_CLOSE_OF_A_SHARE,
            "a capped exit behind a piece filled in part and a close of a share",
        ),
        *_each_runner(
            RESTING_EXIT_BEHIND_A_PIECE_FILLED_IN_PART_IN_EXIT_ONLY_MODE,
            "a resting exit behind a piece filled in part in exit-only mode",
            LIVE_RUNNERS,
        ),
        *_each_runner(
            CAPPED_EXIT_BEHIND_AN_ENTRY_WHOSE_FILL_IN_PART_IS_UNREAD,
            "a capped exit behind an entry whose fill in part is unread",
        ),
        *_each_runner(
            CAPPED_EXIT_BEHIND_AN_UNREAD_FILL_ON_A_POSITION_NO_READ_ANSWERS,
            "a capped exit behind an unread fill on a position no read answers",
        ),
        *_in_every_listing_of_profiles(
            EXITS_BESIDE_A_TAKE_PROFIT_BOOKED_AFTER_ITS_ENTRY,
            "exits beside a take-profit booked after its entry",
        ),
        *_in_every_listing_of_profiles(
            CAPPED_EXIT_BESIDE_A_TAKE_PROFIT_BOOKED_AFTER_AN_ENTRY_GIVING_UP,
            "a capped exit beside a take-profit booked after an entry giving up",
        ),
        *_in_every_listing_of_profiles(
            EXIT_BESIDE_A_TAKE_PROFIT_BOOKED_AFTER_AN_ENTRY_WHOSE_FILL_IS_UNREAD,
            "an exit beside a take-profit booked after an entry whose fill is unread",
        ),
        *_in_every_listing_of_profiles(
            EXIT_OF_THE_SHORT_BEHIND_AN_ENTRY_AND_ITS_TAKE_PROFIT_OF_THE_LONG,
            "an exit of the short behind an entry and its take-profit of the long",
        ),
        *_in_every_listing_of_profiles(
            EXITS_OF_THE_SHORT_AROUND_AN_ENTRY_AND_ITS_TAKE_PROFIT_OF_THE_LONG,
            "exits of the short around an entry and its take-profit of the long",
        ),
        *_each_runner(
            TRIGGER_EXIT_BESIDE_THE_ENTRIES_GIVING_IT_ROOM_PAST_THE_BUDGET,
            "a trigger exit beside the entries giving it room past the budget",
        ),
        *_each_runner(
            TRIGGER_EXIT_BESIDE_THE_ENTRIES_GIVING_IT_ROOM_PAST_THE_BOUND,
            "a trigger exit beside the entries giving it room past the bound",
        ),
        *_each_runner(
            RESTING_EXIT_BESIDE_THE_PLAIN_PART_GIVING_IT_ROOM_PAST_THE_BUDGET,
            "a resting exit beside the plain part giving it room past the budget",
        ),
        *_each_runner(
            CAPPED_EXIT_BESIDE_A_RESTING_EXIT_AND_AN_ENTRY_GIVING_IT_ROOM_PAST_THE_BOUND,
            "a capped exit beside a resting exit and an entry giving it room past the bound",
        ),
        *_in_each_listing(
            TRIGGER_EXIT_AWAITED_BESIDE_A_CLOSE_GIVING_IT_ROOM,
            "a trigger exit awaited beside a close giving it room",
            (0, 1, 3, 2),
            (0, 2, 1, 3),
            (0, 2, 3, 1),
            (0, 3, 1, 2),
            (0, 3, 2, 1),
            (1, 0, 2, 3),
            (1, 0, 3, 2),
            (1, 3, 0, 2),
            (3, 0, 1, 2),
            (3, 0, 2, 1),
            (3, 1, 0, 2),
        ),
    ],
)
async def test_every_exit_is_delivered(scenario, run, outcomes):
    outcome = await outcomes.of(scenario, run)

    assert_scenario_delivered(scenario, outcome)


@pytest.mark.parametrize(
    ("scenario", "run"),
    [
        *_each_runner(
            TRIGGER_EXIT_SENT_BEFORE_THE_EXITS_GIVING_IT_ROOM,
            "as booked",
        ),
        *_each_runner(
            TRIGGER_EXIT_SENT_BEFORE_THE_EXITS_GIVING_IT_ROOM_LISTED_AGAIN,
            "listed again",
        ),
    ],
)
async def test_a_trigger_exit_rests_what_the_position_holds_for_it_when_sent(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert_scenario_delivered(scenario, outcome)


@pytest.mark.parametrize(
    ("scenario", "listed", "run"),
    [
        *_listed_again(
            CAPPED_EXIT_GIVEN_ROOM_BY_A_PLAIN_EXIT_WAITING_ON_ANOTHER,
            CAPPED_EXIT_GIVEN_ROOM_LISTED_AGAIN,
            "a capped exit given room by a plain exit waiting on another",
            tuple(RUNNERS),
        ),
        *_listed_again(
            EXIT_BESIDE_A_PROFILES_EXIT_WAITING_ON_ITS_TWIN,
            EXIT_BESIDE_A_PROFILES_EXIT_WAITING_ON_ITS_TWIN_LISTED_AGAIN,
            "an exit beside a profile's exit waiting on its twin",
            tuple(RUNNERS),
        ),
        *_listed_again(
            ENTRY_OF_A_HOLDER_BESIDE_A_CAPPED_EXIT_ON_ITS_OTHER_SIDE,
            ENTRY_OF_A_HOLDER_BESIDE_A_CAPPED_EXIT_LISTED_AGAIN,
            "a holder's entry beside a capped exit on its other side",
            tuple(RUNNERS),
        ),
        *_listed_again(
            EXITS_WAITING_ON_ONE_BESIDE_AN_EARLIER_TAG,
            EXITS_WAITING_ON_ONE_BESIDE_AN_EARLIER_TAG_LISTED_AGAIN,
            "exits waiting on one beside an earlier tag",
            tuple(RUNNERS),
        ),
        *_listed_again(
            CAPPED_EXIT_BESIDE_ENTRIES_FILLED_IN_PART,
            CAPPED_EXIT_BESIDE_ENTRIES_FILLED_IN_PART_LISTED_AGAIN,
            "a capped exit beside entries filled in part",
            tuple(RUNNERS),
        ),
        *_listed_again(
            TRIGGER_AND_LIMIT_EXITS_OF_TWO_PROFILES,
            TRIGGER_AND_LIMIT_EXITS_OF_TWO_PROFILES_LISTED_AGAIN,
            "trigger and limit exits of two profiles",
            tuple(RUNNERS),
        ),
        *_listed_again(
            RESTING_EXITS_AWAITED_BY_EXITS_OF_OTHER_PROFILES,
            RESTING_EXITS_AWAITED_BY_EXITS_OF_OTHER_PROFILES_LISTED_AGAIN,
            "resting exits awaited by exits of other profiles",
            tuple(RUNNERS),
        ),
        *_listed_again(
            HOLDERS_EXIT_BOOKED_AFTER_AN_ENTRY_IN_EXIT_ONLY_MODE,
            HOLDERS_EXIT_BOOKED_AFTER_AN_ENTRY_LISTED_AGAIN,
            "a holder's exit booked after an entry in exit-only mode",
            LIVE_RUNNERS,
        ),
        *_listed_again(
            TRIGGER_EXIT_SENT_BEFORE_THE_EXITS_GIVING_IT_ROOM,
            TRIGGER_EXIT_SENT_BEFORE_THE_EXITS_GIVING_IT_ROOM_LISTED_AGAIN,
            "a trigger exit sent before the exits giving it room",
            tuple(RUNNERS),
        ),
    ],
)
async def test_the_listing_ends_alike(scenario, listed, run, outcomes):
    outcome = await outcomes.of(scenario, run)

    await assert_listing_ends_alike(scenario, listed, outcome, run)


@pytest.mark.parametrize("runner", LIVE_RUNNERS)
async def test_an_entry_in_exit_only_mode_ends_alike_in_every_listing(runner):
    await assert_listing_independent(
        ENTRY_IN_EXIT_ONLY_MODE_BESIDE_A_HOLDERS_EXIT, RUNNERS[runner]
    )


@pytest.mark.parametrize(
    ("scenario", "run"),
    [
        *_each_runner(
            EXIT_SIZED_AFTER_A_CLOSE_OF_A_SHARE_BESIDE_AN_ENTRY_RESENT,
            "an exit sized after a close of a share beside an entry resent",
        ),
        *_each_runner(
            EXIT_AFTER_A_CLOSE_RESENT_ONCE_THE_POSITION_IS_GONE,
            "an exit after a close resent once the position is gone",
        ),
        *_each_runner(
            EXIT_AFTER_A_WHOLE_CLOSE_RESENT,
            "an exit after a whole close resent",
        ),
        *_each_runner(
            CAPPED_EXIT_BEHIND_A_PIECE_FILLED_IN_PART_AND_A_CLOSE_OF_A_SHARE,
            "a capped exit behind a piece filled in part and a close of a share",
        ),
        *_each_runner(
            RESTING_EXIT_BEHIND_A_PIECE_FILLED_IN_PART_IN_EXIT_ONLY_MODE,
            "a resting exit behind a piece filled in part in exit-only mode",
            LIVE_RUNNERS,
        ),
        *_each_runner(
            EXITS_BEHIND_A_PIECE_FILLED_IN_PART_AND_A_WHOLE_CLOSE,
            "exits behind a piece filled in part and a whole close",
        ),
    ],
)
async def test_no_exit_sized_after_a_close_is_refused_for_the_position(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert_no_position_refusal(outcome)


@pytest.mark.parametrize(
    ("scenario", "run"),
    [
        *_each_runner(
            BATCH_OF_AN_EXIT_AND_AN_ENTRY_BEHIND_A_CLOSE_IN_EXIT_ONLY_MODE,
            "as booked",
            LIVE_RUNNERS,
        ),
        *_each_runner(
            BATCH_BEHIND_A_CLOSE_IN_EXIT_ONLY_MODE_LISTED_AGAIN,
            "listed again",
            LIVE_RUNNERS,
        ),
    ],
)
async def test_a_batch_carrying_a_reducing_peer_in_exit_only_mode_delivers_its_exit(
    scenario, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert_scenario_delivered(scenario, outcome)
    assert [record for record in outcome.records if record.levelno >= ERROR] == []


@pytest.mark.parametrize("runner", LIVE_RUNNERS)
async def test_an_entry_in_exit_only_mode_leaves_the_room_of_every_exit_of_its_account(
    runner,
):
    await assert_listing_independent(
        ENTRY_IN_EXIT_ONLY_MODE_BESIDE_TRIGGER_EXITS_AND_AN_EXIT_OF_A_LATER_LANE,
        RUNNERS[runner],
    )


@pytest.mark.parametrize("runner", list(RUNNERS))
async def test_two_take_profits_beside_a_capped_exit_end_alike_in_every_listing(runner):
    await assert_listing_independent(
        TWO_TAKE_PROFITS_BESIDE_A_CAPPED_EXIT_AND_AN_ENTRY, RUNNERS[runner]
    )


@pytest.mark.parametrize("runner", LIVE_RUNNERS)
async def test_a_batch_peer_booked_as_no_exit_keeps_the_room_of_an_awaiting_exit(
    runner,
):
    outcome = await RUNNERS[runner](
        BATCH_OF_AN_ENTRY_AND_AN_EXIT_AWAITED_IN_EXIT_ONLY_MODE
    )

    assert calls_of(outcome) == [
        [(E, SELL, 1, REDUCE_ONLY)],
        [(C, SELL, 1, REDUCE_ONLY)],
    ]


@pytest.mark.parametrize("runner", list(RUNNERS))
async def test_a_reduce_only_piece_counted_by_its_fill_reads_each_fill_once(runner):
    outcome = await RUNNERS[runner](
        PLAIN_EXIT_BEHIND_A_REDUCE_ONLY_PIECE_FILLED_IN_PART
    )

    assert set(outcome.fill_reads.values()) == {1}


@pytest.mark.parametrize("runner", list(RUNNERS))
@pytest.mark.parametrize(
    ("scenario", "kinds"),
    [
        pytest.param(
            TAKE_PROFIT_BOOKED_WITHOUT_AFTER_AHEAD_OF_ITS_PROFILES_EXIT,
            [LIMIT, MARKET],
            id="a take-profit booked without after holds its profile's exit",
        ),
        pytest.param(
            TAKE_PROFIT_BOOKED_AFTER_NOTHING_AHEAD_OF_ITS_PROFILES_EXIT,
            [LIMIT, MARKET],
            id="a take-profit booked after nothing holds its profile's exit",
        ),
        pytest.param(
            TAKE_PROFIT_BOOKED_AFTER_AN_ORDER_AHEAD_OF_ITS_PROFILES_EXIT,
            [MARKET],
            id="a take-profit booked after an order of its lane holds none",
        ),
        pytest.param(
            TAKE_PROFIT_BOOKED_WITHOUT_AFTER_BEHIND_A_CLOSE_AHEAD_OF_ITS_PROFILES_EXIT,
            [LIMIT, MARKET],
            id="a take-profit booked without after behind a close holds its profile's exit",
        ),
    ],
)
async def test_a_take_profit_holds_its_profiles_later_exit_by_how_it_was_booked(
    scenario, kinds, runner
):
    outcome = await RUNNERS[runner](scenario)

    assert [arrival.kind for arrival in outcome.arrivals if arrival.tag == A] == kinds


@pytest.mark.parametrize("runner", list(RUNNERS))
async def test_trigger_exits_in_one_batch_reach_the_venue_in_the_tie_order(runner):
    await assert_listing_independent(
        TRIGGER_EXITS_IN_ONE_BATCH_BESIDE_A_PLAIN_EXIT, RUNNERS[runner]
    )
