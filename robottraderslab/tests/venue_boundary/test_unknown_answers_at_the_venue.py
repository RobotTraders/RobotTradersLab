import logging
from dataclasses import replace
from functools import partial

import pytest
from venue_double_helpers import (
    BUY,
    ETH,
    SELL,
    Answer,
    FillsPart,
    Judging,
    VenueOptions,
)
from venue_invariant_helpers import (
    assert_listing_independent,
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

pytestmark = pytest.mark.looptime

B_ENTRY = "b entry"
C_ENTRY = "c entry"
D_ENTRY = "d entry"
CUT = "is cut by"
SKIPPED = "skipped after"
UNREAD = "could not be read"
REFUSED_EXIT = "Exit refused"

FLAT_NET_ON_AN_UNREADABLE_POSITION = Scenario(
    held={A: 1, B: -1},
    bookings=(
        exits(A, 1),
        exits(B, 1, reduce_only=REDUCE_ONLY),
        market_entry(C, BUY, 2),
    ),
    venue=VenueOptions(positions_unreadable=True),
    end=EndState(shares={B: -1, C: 2}, venue=1),
)
FLAT_NET_IN_ONE_BATCH_ON_AN_UNREADABLE_POSITION = replace(
    FLAT_NET_ON_AN_UNREADABLE_POSITION,
    bookings=(Batch(orders=FLAT_NET_ON_AN_UNREADABLE_POSITION.bookings),),
)
FLAT_NET_OF_FOUR_PROFILES_MIRRORED_ON_AN_UNREADABLE_POSITION = Scenario(
    held={A: -2, B: 1, D: 1},
    bookings=(
        exits(A, 2),
        exits(B, 1, reduce_only=REDUCE_ONLY),
        exits(D, 1, reduce_only=REDUCE_ONLY),
        market_entry(C, SELL, 3),
    ),
    venue=VenueOptions(positions_unreadable=True),
    end=EndState(shares={B: 1, C: -3, D: 1}, venue=-1),
)
FLAT_NET_OF_FIVE_PROFILES_ON_AN_UNREADABLE_POSITION = Scenario(
    held={A: 1, B: -1, D: 1, E: -1},
    bookings=(
        exits(A, 1),
        exits(D, 1),
        exits(B, 1, reduce_only=REDUCE_ONLY),
        exits(E, 1, reduce_only=REDUCE_ONLY),
        market_entry(C, BUY, 3),
    ),
    venue=VenueOptions(positions_unreadable=True),
    end=EndState(shares={B: -1, C: 3, E: -1}, venue=1),
)
FLAT_NET_ON_A_POSITION_READ_TIMING_OUT = replace(
    FLAT_NET_ON_AN_UNREADABLE_POSITION,
    venue=VenueOptions(position_reads_time_out=True),
)

EXIT_BEHIND_AN_ENTRY_LANDING_LATE = Scenario(
    held={A: 3},
    bookings=(market_entry(B, SELL, 2, label=B_ENTRY), exits(A, 2, after=(B_ENTRY,))),
    venue=VenueOptions(answers={B: Answer.LANDS_LATE}),
    end=EndState(shares={A: 2}, venue=2),
)
EXIT_BEHIND_AN_ENTRY_LANDING_LATE_MIRRORED = Scenario(
    held={A: -3},
    bookings=(market_entry(B, BUY, 2, label=B_ENTRY), exits(A, 2, after=(B_ENTRY,))),
    venue=VenueOptions(answers={B: Answer.LANDS_LATE}),
    end=EndState(shares={A: -2}, venue=-2),
)
EXIT_BESIDE_AN_ENTRY_LANDING_LATE_IN_ONE_BATCH = Scenario(
    held={A: 3},
    bookings=(Batch(orders=(market_entry(B, SELL, 2), exits(A, 2))),),
    venue=VenueOptions(answers={B: Answer.LANDS_LATE}),
    end=EndState(shares={A: 1}, venue=1),
)
EXIT_BEHIND_AN_ENTRY_LANDING_LATE_ON_ITS_SIDE = Scenario(
    held={A: 2, C: -2},
    bookings=(market_entry(B, BUY, 1, label=B_ENTRY), exits(A, 2, after=(B_ENTRY,))),
    venue=VenueOptions(answers={B: Answer.LANDS_LATE}),
    end=EndState(shares={A: 2, C: -2}, venue=0),
)
EXIT_BEHIND_AN_ENTRY_LANDING_LATE_ON_ITS_SIDE_MIRRORED = Scenario(
    held={A: -2, C: 2},
    bookings=(market_entry(B, SELL, 1, label=B_ENTRY), exits(A, 2, after=(B_ENTRY,))),
    venue=VenueOptions(answers={B: Answer.LANDS_LATE}),
    end=EndState(shares={A: -2, C: 2}, venue=0),
)
EXIT_WITHIN_THE_FILLED_BOUND_OF_AN_ENTRY_LANDING_LATE = Scenario(
    held={A: 1, C: -1},
    bookings=(market_entry(B, BUY, 1, label=B_ENTRY), exits(A, 1, after=(B_ENTRY,))),
    venue=VenueOptions(answers={B: Answer.LANDS_LATE}),
    end=EndState(shares={A: 1, C: -1}, venue=0),
)
EXIT_WITHIN_THE_FILLED_BOUND_OF_AN_ENTRY_LANDING_LATE_MIRRORED = Scenario(
    held={A: -1, C: 1},
    bookings=(market_entry(B, SELL, 1, label=B_ENTRY), exits(A, 1, after=(B_ENTRY,))),
    venue=VenueOptions(answers={B: Answer.LANDS_LATE}),
    end=EndState(shares={A: -1, C: 1}, venue=0),
)
EXIT_BEHIND_AN_ENTRY_LANDING_LATE_AGAINST_IT = Scenario(
    held={A: 1, C: -1},
    bookings=(market_entry(B, SELL, 1, label=B_ENTRY), exits(A, 1, after=(B_ENTRY,))),
    venue=VenueOptions(answers={B: Answer.LANDS_LATE}),
    end=EndState(shares={A: 1, C: -1}, venue=0),
)
EXIT_BESIDE_AN_ENTRY_LANDING_LATE_IN_ONE_BATCH_MIRRORED = Scenario(
    held={A: -3},
    bookings=(Batch(orders=(market_entry(B, BUY, 2), exits(A, 2))),),
    venue=VenueOptions(answers={B: Answer.LANDS_LATE}),
    end=EndState(shares={A: -1}, venue=-1),
)
EXIT_BESIDE_AN_ENTRY_LANDING_LATE_ON_ITS_SIDE_IN_ONE_BATCH = Scenario(
    held={A: 2, C: -2},
    bookings=(Batch(orders=(market_entry(B, BUY, 1), exits(A, 2))),),
    venue=VenueOptions(answers={B: Answer.LANDS_LATE}),
    end=EndState(shares={C: -2}, venue=-2),
)
EXIT_BESIDE_AN_ENTRY_LANDING_LATE_ON_ITS_SIDE_IN_ONE_BATCH_MIRRORED = Scenario(
    held={A: -2, C: 2},
    bookings=(Batch(orders=(market_entry(B, SELL, 1), exits(A, 2))),),
    venue=VenueOptions(answers={B: Answer.LANDS_LATE}),
    end=EndState(shares={C: 2}, venue=2),
)
EXIT_WITHIN_THE_FILLED_BOUND_OF_AN_ENTRY_LANDING_LATE_IN_ONE_BATCH = Scenario(
    held={A: 1, C: -1},
    bookings=(Batch(orders=(market_entry(B, BUY, 1), exits(A, 1))),),
    venue=VenueOptions(answers={B: Answer.LANDS_LATE}),
    end=EndState(shares={A: 1, C: -1}, venue=0),
)
EXIT_WITHIN_THE_FILLED_BOUND_OF_AN_ENTRY_LANDING_LATE_IN_ONE_BATCH_MIRRORED = Scenario(
    held={A: -1, C: 1},
    bookings=(Batch(orders=(market_entry(B, SELL, 1), exits(A, 1))),),
    venue=VenueOptions(answers={B: Answer.LANDS_LATE}),
    end=EndState(shares={A: -1, C: 1}, venue=0),
)
EXIT_BESIDE_AN_ENTRY_THAT_NEVER_LANDS_IN_ONE_BATCH = replace(
    EXIT_BESIDE_AN_ENTRY_LANDING_LATE_IN_ONE_BATCH,
    venue=VenueOptions(answers={B: Answer.NEVER_LANDS}),
)
EXIT_BESIDE_AN_ENTRY_THAT_NEVER_LANDS_IN_ONE_BATCH_MIRRORED = replace(
    EXIT_BESIDE_AN_ENTRY_LANDING_LATE_IN_ONE_BATCH_MIRRORED,
    venue=VenueOptions(answers={B: Answer.NEVER_LANDS}),
)
EXIT_BEHIND_AN_ENTRY_THAT_NEVER_LANDS = replace(
    EXIT_BEHIND_AN_ENTRY_LANDING_LATE,
    venue=VenueOptions(answers={B: Answer.NEVER_LANDS}),
)
EXIT_BEHIND_AN_ENTRY_THAT_NEVER_LANDS_MIRRORED = replace(
    EXIT_BEHIND_AN_ENTRY_LANDING_LATE_MIRRORED,
    venue=VenueOptions(answers={B: Answer.NEVER_LANDS}),
)
CLOSE_OVER_AN_ENTRY_THAT_NEVER_LANDS = Scenario(
    held={B: 3, C: -3},
    bookings=(market_entry(C, BUY, 1, label=C_ENTRY), closes(B, after=(C_ENTRY,))),
    venue=VenueOptions(answers={C: Answer.NEVER_LANDS}),
    end=EndState(shares={B: 3, C: -3}, venue=0),
)
EXIT_BEHIND_AN_UNREAD_FILL_AND_AN_ENTRY_LANDING_LATE = Scenario(
    held={A: 3},
    bookings=(
        market_entry(B, SELL, 1, label=B_ENTRY),
        market_entry(D, SELL, 1, label=D_ENTRY),
        exits(A, 2, after=(B_ENTRY, D_ENTRY)),
    ),
    venue=VenueOptions(answers={B: Answer.READS_NO_FILL, D: Answer.LANDS_LATE}),
    end=EndState(shares={A: 2, B: -1}, venue=1),
)
EXIT_BEHIND_AN_ENTRY_GIVING_UP_AND_ONE_LANDING_LATE = replace(
    EXIT_BEHIND_AN_UNREAD_FILL_AND_AN_ENTRY_LANDING_LATE,
    venue=VenueOptions(answers={B: Answer.GIVES_UP, D: Answer.LANDS_LATE}),
)
EXIT_BEHIND_AN_ENTRY_GIVING_UP_AND_ONE_NEVER_LANDING = replace(
    EXIT_BEHIND_AN_UNREAD_FILL_AND_AN_ENTRY_LANDING_LATE,
    venue=VenueOptions(answers={B: Answer.GIVES_UP, D: Answer.NEVER_LANDS}),
)

BATCH_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD = Scenario(
    held={A: 1, C: 3, D: -4},
    bookings=(
        market_entry(B, BUY, 3, label=B_ENTRY),
        Batch(
            orders=(exits(A, 1, reduce_only=REDUCE_ONLY), exits(C, 3)),
            after=(B_ENTRY,),
        ),
    ),
    venue=VenueOptions(answers={B: FillsPart(1.0, readable=False)}),
    end=EndState(shares={B: 1, D: -4}, venue=-3),
)

ONE_OF_THREE_FILLED_UNREAD = FillsPart(1.0, readable=False)
CAPPED_EXITS_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD = Scenario(
    held={A: 3, C: 1, D: -3},
    bookings=(
        market_entry(B, BUY, 2, label=B_ENTRY),
        exits(A, 3, reduce_only=REDUCE_ONLY, after=(B_ENTRY,)),
        exits(C, 1, reduce_only=REDUCE_ONLY, after=(B_ENTRY,)),
    ),
    venue=VenueOptions(answers={B: ONE_OF_THREE_FILLED_UNREAD}),
    end=EndState(shares={A: 1, B: 1, C: 1, D: -3}, venue=0),
)
CAPPED_EXITS_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_MIRRORED = Scenario(
    held={A: -3, C: -1, D: 3},
    bookings=(
        market_entry(B, SELL, 2, label=B_ENTRY),
        exits(A, 3, reduce_only=REDUCE_ONLY, after=(B_ENTRY,)),
        exits(C, 1, reduce_only=REDUCE_ONLY, after=(B_ENTRY,)),
    ),
    venue=VenueOptions(answers={B: ONE_OF_THREE_FILLED_UNREAD}),
    end=EndState(shares={A: -1, B: -1, C: -1, D: 3}, venue=0),
)
CAPPED_EXITS_OF_A_BATCH_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD = replace(
    CAPPED_EXITS_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD,
    bookings=(
        market_entry(B, BUY, 2, label=B_ENTRY),
        Batch(
            orders=(
                exits(A, 3, reduce_only=REDUCE_ONLY),
                exits(C, 1, reduce_only=REDUCE_ONLY),
            ),
            after=(B_ENTRY,),
        ),
    ),
)
CAPPED_EXITS_OF_FIVE_PROFILES_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD = Scenario(
    held={A: 3, C: 1, E: 1, D: -4},
    bookings=(
        market_entry(B, BUY, 2, label=B_ENTRY),
        exits(A, 3, reduce_only=REDUCE_ONLY, after=(B_ENTRY,)),
        exits(C, 1, reduce_only=REDUCE_ONLY, after=(B_ENTRY,)),
        exits(E, 1, reduce_only=REDUCE_ONLY, after=(B_ENTRY,)),
    ),
    venue=VenueOptions(answers={B: ONE_OF_THREE_FILLED_UNREAD}),
    end=EndState(shares={A: 1, B: 1, C: 1, E: 1, D: -4}, venue=0),
)
EXIT_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD = Scenario(
    held={C: 3, D: -3},
    bookings=(market_entry(B, BUY, 3, label=B_ENTRY), exits(C, 3, after=(B_ENTRY,))),
    venue=VenueOptions(answers={B: ONE_OF_THREE_FILLED_UNREAD}),
    end=EndState(shares={B: 1, D: -3}, venue=-2),
)
EXIT_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_MIRRORED = Scenario(
    held={C: -3, D: 3},
    bookings=(market_entry(B, SELL, 3, label=B_ENTRY), exits(C, 3, after=(B_ENTRY,))),
    venue=VenueOptions(answers={B: ONE_OF_THREE_FILLED_UNREAD}),
    end=EndState(shares={B: -1, D: 3}, venue=2),
)
PLAIN_EXITS_OF_A_BATCH_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD = Scenario(
    held={A: 2, C: 2, D: -4},
    bookings=(
        market_entry(B, BUY, 3, label=B_ENTRY),
        Batch(orders=(exits(A, 2), exits(C, 2)), after=(B_ENTRY,)),
    ),
    venue=VenueOptions(answers={B: ONE_OF_THREE_FILLED_UNREAD}),
    end=EndState(shares={B: 1, D: -4}, venue=-3),
)
PLAIN_EXITS_OF_A_BATCH_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_MIRRORED = Scenario(
    held={A: -2, C: -2, D: 4},
    bookings=(
        market_entry(B, SELL, 3, label=B_ENTRY),
        Batch(orders=(exits(A, 2), exits(C, 2)), after=(B_ENTRY,)),
    ),
    venue=VenueOptions(answers={B: ONE_OF_THREE_FILLED_UNREAD}),
    end=EndState(shares={B: -1, D: 4}, venue=3),
)
PLAIN_EXITS_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD = replace(
    PLAIN_EXITS_OF_A_BATCH_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD,
    bookings=(
        market_entry(B, BUY, 3, label=B_ENTRY),
        exits(A, 2, after=(B_ENTRY,)),
        exits(C, 2, after=(B_ENTRY,)),
    ),
)
CAPPED_EXIT_BEHIND_AN_ENTRY_TAKING_ITS_ROOM_FILLED_IN_PART_UNREAD = Scenario(
    held={A: 3},
    bookings=(
        market_entry(B, SELL, 2, label=B_ENTRY),
        exits(A, 3, reduce_only=REDUCE_ONLY, after=(B_ENTRY,)),
    ),
    venue=VenueOptions(answers={B: ONE_OF_THREE_FILLED_UNREAD}),
    end=EndState(shares={A: 1, B: -1}, venue=0),
)
BATCH_OF_A_PIECE_WITHIN_EVERY_OUTCOME_AND_ONE_BEYOND = Scenario(
    held={A: 1, C: 2, D: -2},
    bookings=(
        market_entry(B, BUY, 2, label=B_ENTRY),
        Batch(
            orders=(exits(A, 1, reduce_only=REDUCE_ONLY), exits(C, 2)),
            after=(B_ENTRY,),
        ),
    ),
    venue=VenueOptions(answers={B: ONE_OF_THREE_FILLED_UNREAD}),
    end=EndState(shares={B: 1, D: -2}, venue=-1),
)
BATCH_OF_THREE_ITS_MIDDLE_MEMBER_BEHIND_THE_READ = Scenario(
    held={A: 1, C: 3, E: 1, D: -2},
    bookings=(
        market_entry(B, BUY, 3, label=B_ENTRY),
        Batch(
            orders=(exits(A, 1, reduce_only=REDUCE_ONLY), exits(C, 3), exits(E, 1)),
            after=(B_ENTRY,),
        ),
    ),
    venue=VenueOptions(answers={B: ONE_OF_THREE_FILLED_UNREAD}),
    end=EndState(shares={B: 1, D: -2}, venue=-1),
)
BATCH_OF_THREE_ITS_MIDDLE_PIECE_WITHIN_EVERY_OUTCOME = Scenario(
    held={A: 1, C: 3},
    eth_held={E: 1},
    bookings=(
        market_entry(B, SELL, 2, label=B_ENTRY),
        Batch(
            orders=(
                exits(A, 1, reduce_only=REDUCE_ONLY),
                exits(C, 3),
                exits(E, 1, symbol=ETH),
            ),
            after=(B_ENTRY,),
        ),
    ),
    venue=VenueOptions(answers={B: ONE_OF_THREE_FILLED_UNREAD}),
    end=EndState(shares={B: -1}, venue=-1),
)
UNREADABLE = VenueOptions(
    answers={B: ONE_OF_THREE_FILLED_UNREAD}, positions_unreadable=True
)
CAPPED_EXITS_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_THE_READ_FAILING = replace(
    CAPPED_EXITS_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD,
    venue=UNREADABLE,
    end=EndState(shares={A: 2, B: 1, C: 1, D: -3}, venue=1),
)
CAPPED_EXITS_OF_A_BATCH_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_THE_READ_FAILING = (
    replace(
        CAPPED_EXITS_OF_A_BATCH_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD,
        venue=UNREADABLE,
        end=EndState(shares={A: 2, B: 1, C: 1, D: -3}, venue=1),
    )
)
EXIT_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_THE_READ_FAILING = replace(
    EXIT_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD,
    venue=UNREADABLE,
    end=EndState(shares={B: 1, C: 3, D: -3}, venue=1),
)
PLAIN_EXITS_OF_A_BATCH_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_THE_READ_FAILING = replace(
    PLAIN_EXITS_OF_A_BATCH_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD,
    venue=UNREADABLE,
    end=EndState(shares={A: 2, B: 1, C: 2, D: -4}, venue=1),
)
CAPPED_EXITS_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_MIRRORED_THE_READ_FAILING = replace(
    CAPPED_EXITS_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_MIRRORED,
    venue=UNREADABLE,
    end=EndState(shares={A: -2, B: -1, C: -1, D: 3}, venue=-1),
)
EXIT_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_MIRRORED_THE_READ_FAILING = replace(
    EXIT_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_MIRRORED,
    venue=UNREADABLE,
    end=EndState(shares={B: -1, C: -3, D: 3}, venue=-1),
)
PLAIN_EXITS_OF_A_BATCH_MIRRORED_THE_READ_FAILING = replace(
    PLAIN_EXITS_OF_A_BATCH_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_MIRRORED,
    venue=UNREADABLE,
    end=EndState(shares={A: -2, B: -1, C: -2, D: 4}, venue=-1),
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
READ_FAILING = [
    pytest.param(
        FLAT_NET_ON_AN_UNREADABLE_POSITION,
        [[(C, BUY, 2, PLAIN)], [(A, SELL, 1, REDUCE_ONLY)]],
        id="a flat net",
    ),
    pytest.param(
        FLAT_NET_IN_ONE_BATCH_ON_AN_UNREADABLE_POSITION,
        [[(C, BUY, 2, PLAIN)], [(A, SELL, 1, REDUCE_ONLY)]],
        id="a flat net in one batch",
    ),
    pytest.param(
        FLAT_NET_OF_FOUR_PROFILES_MIRRORED_ON_AN_UNREADABLE_POSITION,
        [[(C, SELL, 3, PLAIN)], [(A, BUY, 2, REDUCE_ONLY)]],
        id="a flat net of four profiles, mirrored",
    ),
    pytest.param(
        FLAT_NET_OF_FIVE_PROFILES_ON_AN_UNREADABLE_POSITION,
        [
            [(C, BUY, 3, PLAIN)],
            [(A, SELL, 1, REDUCE_ONLY)],
            [(D, SELL, 1, REDUCE_ONLY)],
        ],
        id="a flat net of five profiles",
    ),
    pytest.param(
        FLAT_NET_ON_A_POSITION_READ_TIMING_OUT,
        [[(C, BUY, 2, PLAIN)], [(A, SELL, 1, REDUCE_ONLY)]],
        id="a flat net, the read timing out past its attempts",
    ),
]
ANSWER_NEVER_CAME = [
    pytest.param(
        EXIT_BEHIND_AN_ENTRY_LANDING_LATE,
        [[(B, SELL, 2, PLAIN)], [(A, SELL, 1, REDUCE_ONLY)]],
        1,
        "WARNING",
        id="an exit behind an entry landing late",
    ),
    pytest.param(
        EXIT_BEHIND_AN_ENTRY_LANDING_LATE_MIRRORED,
        [[(B, BUY, 2, PLAIN)], [(A, BUY, 1, REDUCE_ONLY)]],
        1,
        "WARNING",
        id="an exit behind an entry landing late, mirrored",
    ),
    pytest.param(
        EXIT_BESIDE_AN_ENTRY_LANDING_LATE_IN_ONE_BATCH,
        [[(A, SELL, 2, REDUCE_ONLY), (B, SELL, 2, PLAIN)]],
        0,
        "ERROR",
        id="an exit beside an entry landing late in one batch",
    ),
    pytest.param(
        EXIT_BESIDE_AN_ENTRY_LANDING_LATE_IN_ONE_BATCH_MIRRORED,
        [[(A, BUY, 2, REDUCE_ONLY), (B, BUY, 2, PLAIN)]],
        0,
        "ERROR",
        id="an exit beside an entry landing late in one batch, mirrored",
    ),
    pytest.param(
        EXIT_BEHIND_AN_ENTRY_LANDING_LATE_ON_ITS_SIDE,
        [[(B, BUY, 1, PLAIN)]],
        1,
        "WARNING",
        id="an exit behind an entry landing late on the side it closes",
    ),
    pytest.param(
        EXIT_BEHIND_AN_ENTRY_LANDING_LATE_ON_ITS_SIDE_MIRRORED,
        [[(B, SELL, 1, PLAIN)]],
        1,
        "WARNING",
        id="an exit behind an entry landing late on the side it closes, mirrored",
    ),
    pytest.param(
        EXIT_WITHIN_THE_FILLED_BOUND_OF_AN_ENTRY_LANDING_LATE,
        [[(B, BUY, 1, PLAIN)]],
        1,
        "WARNING",
        id="an exit within the filled bound of an entry landing late",
    ),
    pytest.param(
        EXIT_WITHIN_THE_FILLED_BOUND_OF_AN_ENTRY_LANDING_LATE_MIRRORED,
        [[(B, SELL, 1, PLAIN)]],
        1,
        "WARNING",
        id="an exit within the filled bound of an entry landing late, mirrored",
    ),
    pytest.param(
        EXIT_WITHIN_THE_FILLED_BOUND_OF_AN_ENTRY_LANDING_LATE_IN_ONE_BATCH,
        [[(B, BUY, 1, PLAIN)]],
        1,
        "WARNING",
        id="an exit within the filled bound of an entry landing late in one batch",
    ),
    pytest.param(
        EXIT_WITHIN_THE_FILLED_BOUND_OF_AN_ENTRY_LANDING_LATE_IN_ONE_BATCH_MIRRORED,
        [[(B, SELL, 1, PLAIN)]],
        1,
        "WARNING",
        id="an exit within the filled bound of an entry landing late in one batch, mirrored",
    ),
    pytest.param(
        EXIT_BEHIND_AN_ENTRY_LANDING_LATE_AGAINST_IT,
        [[(B, SELL, 1, PLAIN)]],
        1,
        "WARNING",
        id="an exit behind an entry landing late against the side it closes",
    ),
    pytest.param(
        EXIT_BEHIND_AN_ENTRY_THAT_NEVER_LANDS,
        [[(B, SELL, 2, PLAIN)], [(A, SELL, 1, REDUCE_ONLY)]],
        1,
        "WARNING",
        id="an exit behind an entry that never lands",
    ),
    pytest.param(
        EXIT_BEHIND_AN_ENTRY_THAT_NEVER_LANDS_MIRRORED,
        [[(B, BUY, 2, PLAIN)], [(A, BUY, 1, REDUCE_ONLY)]],
        1,
        "WARNING",
        id="an exit behind an entry that never lands, mirrored",
    ),
    pytest.param(
        EXIT_BESIDE_AN_ENTRY_THAT_NEVER_LANDS_IN_ONE_BATCH,
        [[(A, SELL, 2, REDUCE_ONLY), (B, SELL, 2, PLAIN)]],
        0,
        "ERROR",
        id="an exit beside an entry that never lands in one batch",
    ),
    pytest.param(
        EXIT_BESIDE_AN_ENTRY_THAT_NEVER_LANDS_IN_ONE_BATCH_MIRRORED,
        [[(A, BUY, 2, REDUCE_ONLY), (B, BUY, 2, PLAIN)]],
        0,
        "ERROR",
        id="an exit beside an entry that never lands in one batch, mirrored",
    ),
    pytest.param(
        CLOSE_OVER_AN_ENTRY_THAT_NEVER_LANDS,
        [[(C, BUY, 1, PLAIN)]],
        1,
        "WARNING",
        id="a close over an entry that never lands",
    ),
    pytest.param(
        EXIT_BEHIND_AN_UNREAD_FILL_AND_AN_ENTRY_LANDING_LATE,
        [[(B, SELL, 1, PLAIN)], [(D, SELL, 1, PLAIN)], [(A, SELL, 1, REDUCE_ONLY)]],
        1,
        "WARNING",
        id="an exit behind an unread fill and an entry landing late",
    ),
    pytest.param(
        EXIT_BEHIND_AN_ENTRY_GIVING_UP_AND_ONE_LANDING_LATE,
        [[(B, SELL, 1, PLAIN)], [(D, SELL, 1, PLAIN)], [(A, SELL, 1, REDUCE_ONLY)]],
        1,
        "WARNING",
        id="an exit behind an entry giving up and one landing late",
    ),
    pytest.param(
        EXIT_BEHIND_AN_ENTRY_GIVING_UP_AND_ONE_NEVER_LANDING,
        [[(B, SELL, 1, PLAIN)], [(D, SELL, 1, PLAIN)], [(A, SELL, 1, REDUCE_ONLY)]],
        1,
        "WARNING",
        id="an exit behind an entry giving up and one never landing",
    ),
]


PART_FILLED_READ_ANSWERING = [
    pytest.param(
        BATCH_OF_A_PIECE_WITHIN_EVERY_OUTCOME_AND_ONE_BEYOND,
        [
            [(B, BUY, 2, PLAIN)],
            [(A, SELL, 1, REDUCE_ONLY)],
            [(C, SELL, 1, REDUCE_ONLY)],
            [(C, SELL, 1, PLAIN)],
        ],
        1,
        id="a batch's piece within every outcome and one beyond it",
    ),
    pytest.param(
        BATCH_OF_THREE_ITS_MIDDLE_MEMBER_BEHIND_THE_READ,
        [
            [(B, BUY, 3, PLAIN)],
            [(A, SELL, 1, REDUCE_ONLY), (E, SELL, 1, REDUCE_ONLY)],
            [(C, SELL, 2, REDUCE_ONLY)],
            [(C, SELL, 1, PLAIN)],
        ],
        1,
        id="a batch of three, its middle member behind the read",
    ),
    pytest.param(
        BATCH_OF_THREE_ITS_MIDDLE_PIECE_WITHIN_EVERY_OUTCOME,
        [
            [(B, SELL, 2, PLAIN)],
            [
                (A, SELL, 1, REDUCE_ONLY),
                (C, SELL, 1, REDUCE_ONLY),
                (E, SELL, 1, REDUCE_ONLY),
            ],
            [(C, SELL, 1, REDUCE_ONLY)],
            [(C, SELL, 1, PLAIN)],
        ],
        1,
        id="a batch of three, its middle piece within every outcome",
    ),
    pytest.param(
        CAPPED_EXITS_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD,
        [[(B, BUY, 2, PLAIN)], [(A, SELL, 2, REDUCE_ONLY)]],
        1,
        id="capped exits apart",
    ),
    pytest.param(
        CAPPED_EXITS_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_MIRRORED,
        [[(B, SELL, 2, PLAIN)], [(A, BUY, 2, REDUCE_ONLY)]],
        1,
        id="capped exits apart, mirrored",
    ),
    pytest.param(
        CAPPED_EXITS_OF_A_BATCH_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD,
        [[(B, BUY, 2, PLAIN)], [(A, SELL, 2, REDUCE_ONLY)]],
        1,
        id="capped exits in one batch",
    ),
    pytest.param(
        CAPPED_EXITS_OF_FIVE_PROFILES_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD,
        [[(B, BUY, 2, PLAIN)], [(A, SELL, 2, REDUCE_ONLY)]],
        1,
        id="capped exits of five profiles",
    ),
    pytest.param(
        EXIT_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD,
        [[(B, BUY, 3, PLAIN)], [(C, SELL, 1, REDUCE_ONLY)], [(C, SELL, 2, PLAIN)]],
        1,
        id="a plain exit",
    ),
    pytest.param(
        EXIT_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_MIRRORED,
        [[(B, SELL, 3, PLAIN)], [(C, BUY, 1, REDUCE_ONLY)], [(C, BUY, 2, PLAIN)]],
        1,
        id="a plain exit, mirrored",
    ),
    pytest.param(
        PLAIN_EXITS_OF_A_BATCH_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD,
        [
            [(B, BUY, 3, PLAIN)],
            [(A, SELL, 1, REDUCE_ONLY)],
            [(A, SELL, 1, PLAIN)],
            [(C, SELL, 2, PLAIN)],
        ],
        1,
        id="plain exits in one batch",
    ),
    pytest.param(
        PLAIN_EXITS_OF_A_BATCH_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_MIRRORED,
        [
            [(B, SELL, 3, PLAIN)],
            [(A, BUY, 1, REDUCE_ONLY)],
            [(A, BUY, 1, PLAIN)],
            [(C, BUY, 2, PLAIN)],
        ],
        1,
        id="plain exits in one batch, mirrored",
    ),
    pytest.param(
        PLAIN_EXITS_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD,
        [
            [(B, BUY, 3, PLAIN)],
            [(A, SELL, 1, REDUCE_ONLY)],
            [(A, SELL, 1, PLAIN)],
            [(C, SELL, 2, PLAIN)],
        ],
        1,
        id="plain exits apart",
    ),
    pytest.param(
        replace(
            PLAIN_EXITS_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD,
            bookings=(
                market_entry(B, BUY, 3, label=B_ENTRY),
                exits(C, 2, after=(B_ENTRY,)),
                exits(A, 2, after=(B_ENTRY,)),
            ),
        ),
        [
            [(B, BUY, 3, PLAIN)],
            [(A, SELL, 1, REDUCE_ONLY)],
            [(A, SELL, 1, PLAIN)],
            [(C, SELL, 2, PLAIN)],
        ],
        1,
        id="plain exits apart, listed again",
    ),
    pytest.param(
        replace(
            CAPPED_EXITS_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD,
            bookings=(
                market_entry(B, BUY, 2, label=B_ENTRY),
                exits(C, 1, reduce_only=REDUCE_ONLY, after=(B_ENTRY,)),
                exits(A, 3, reduce_only=REDUCE_ONLY, after=(B_ENTRY,)),
            ),
        ),
        [[(B, BUY, 2, PLAIN)], [(A, SELL, 2, REDUCE_ONLY)]],
        1,
        id="capped exits apart, listed again",
    ),
    pytest.param(
        CAPPED_EXIT_BEHIND_AN_ENTRY_TAKING_ITS_ROOM_FILLED_IN_PART_UNREAD,
        [
            [(B, SELL, 2, PLAIN)],
            [(A, SELL, 1, REDUCE_ONLY)],
            [(A, SELL, 1, REDUCE_ONLY)],
        ],
        1,
        id="a capped exit behind an entry taking its room",
    ),
]
PART_FILLED_READ_FAILING = [
    pytest.param(
        CAPPED_EXITS_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_THE_READ_FAILING,
        [[(B, BUY, 2, PLAIN)], [(A, SELL, 1, REDUCE_ONLY)]],
        2,
        id="capped exits apart",
    ),
    pytest.param(
        CAPPED_EXITS_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_MIRRORED_THE_READ_FAILING,
        [[(B, SELL, 2, PLAIN)], [(A, BUY, 1, REDUCE_ONLY)]],
        2,
        id="capped exits apart, mirrored",
    ),
    pytest.param(
        CAPPED_EXITS_OF_A_BATCH_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_THE_READ_FAILING,
        [[(B, BUY, 2, PLAIN)], [(A, SELL, 1, REDUCE_ONLY)]],
        2,
        id="capped exits in one batch",
    ),
    pytest.param(
        EXIT_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_THE_READ_FAILING,
        [[(B, BUY, 3, PLAIN)]],
        1,
        id="a plain exit",
    ),
    pytest.param(
        EXIT_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_MIRRORED_THE_READ_FAILING,
        [[(B, SELL, 3, PLAIN)]],
        1,
        id="a plain exit, mirrored",
    ),
    pytest.param(
        PLAIN_EXITS_OF_A_BATCH_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD_THE_READ_FAILING,
        [[(B, BUY, 3, PLAIN)]],
        2,
        id="plain exits in one batch",
    ),
    pytest.param(
        PLAIN_EXITS_OF_A_BATCH_MIRRORED_THE_READ_FAILING,
        [[(B, SELL, 3, PLAIN)]],
        2,
        id="plain exits in one batch, mirrored",
    ),
]


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(("scenario", "calls", "reads"), PART_FILLED_READ_ANSWERING)
async def test_a_part_beyond_what_every_outcome_leaves_waits_for_the_read(
    scenario, calls, reads, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert calls_of(outcome) == calls
    assert_scenario_delivered(scenario, outcome)
    assert outcome.position_reads == reads
    assert _levels_of(outcome, REFUSED_EXIT) == []


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(("scenario", "calls", "cuts"), PART_FILLED_READ_FAILING)
async def test_a_failed_read_sends_what_every_outcome_leaves_closable(
    scenario, calls, cuts, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert calls_of(outcome) == calls
    assert_scenario_delivered(scenario, outcome)
    assert _levels_of(outcome, UNREAD) == ["WARNING"]
    assert _levels_of(outcome, CUT) == ["WARNING"] * cuts
    assert _levels_of(outcome, REFUSED_EXIT) == []


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(("scenario", "calls"), READ_FAILING)
async def test_a_failed_read_keeps_the_count_and_cuts_only_the_plain_parts(
    scenario, calls, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert calls_of(outcome) == calls
    assert_scenario_delivered(scenario, outcome)
    assert _levels_of(outcome, UNREAD) == ["WARNING"]


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(FLAT_NET_ON_AN_UNREADABLE_POSITION, id="a flat net"),
        pytest.param(
            FLAT_NET_IN_ONE_BATCH_ON_AN_UNREADABLE_POSITION,
            id="a flat net in one batch",
        ),
        pytest.param(
            FLAT_NET_OF_FOUR_PROFILES_MIRRORED_ON_AN_UNREADABLE_POSITION,
            id="a flat net of four profiles, mirrored",
        ),
        pytest.param(
            FLAT_NET_OF_FIVE_PROFILES_ON_AN_UNREADABLE_POSITION,
            id="a flat net of five profiles",
        ),
    ],
)
async def test_a_failed_read_ends_alike_in_every_listing(scenario, run):
    await assert_listing_independent(scenario, run)


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(("scenario", "calls", "cuts", "skip_level"), ANSWER_NEVER_CAME)
async def test_a_range_an_unanswered_order_widened_is_sized_on_every_outcome(
    scenario, calls, cuts, skip_level, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert calls_of(outcome) == calls
    assert_scenario_delivered(scenario, outcome)
    assert outcome.position_reads == 0
    assert _levels_of(outcome, SKIPPED) == [skip_level]
    assert _levels_of(outcome, CUT) == ["WARNING"] * cuts
    assert _levels_of(outcome, REFUSED_EXIT) == []


@pytest.mark.parametrize("run", RUNNERS)
@pytest.mark.parametrize(
    ("scenario", "calls"),
    [
        pytest.param(
            EXIT_BESIDE_AN_ENTRY_LANDING_LATE_ON_ITS_SIDE_IN_ONE_BATCH,
            [[(A, SELL, 2, PLAIN)], [(B, BUY, 1, PLAIN)]],
            id="an exit beside an entry landing late on the side it closes",
        ),
        pytest.param(
            EXIT_BESIDE_AN_ENTRY_LANDING_LATE_ON_ITS_SIDE_IN_ONE_BATCH_MIRRORED,
            [[(A, BUY, 2, PLAIN)], [(B, SELL, 1, PLAIN)]],
            id="the same mirrored",
        ),
    ],
)
async def test_a_plain_exit_goes_before_an_entry_of_its_batch_whose_answer_never_comes(
    scenario, calls, run, outcomes
):
    outcome = await outcomes.of(scenario, run)

    assert calls_of(outcome) == calls
    assert_scenario_delivered(scenario, outcome)
    assert outcome.position_reads == 1
    assert _levels_of(outcome, CUT) == []


@pytest.mark.parametrize("run", RUNNERS)
async def test_a_batch_member_left_a_plain_rest_on_a_range_goes_behind_the_read(
    run, outcomes
):
    outcome = await outcomes.of(BATCH_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD, run)

    assert calls_of(outcome) == [
        [(B, BUY, 3, PLAIN)],
        [(A, SELL, 1, REDUCE_ONLY)],
        [(C, SELL, 3, PLAIN)],
    ]
    assert_scenario_delivered(BATCH_BEHIND_AN_ENTRY_FILLED_IN_PART_UNREAD, outcome)
    assert outcome.position_reads == 1
    assert _levels_of(outcome, REFUSED_EXIT) == []


def _levels_of(outcome: Outcome, text: str) -> list[str]:
    return [
        record.levelname
        for record in outcome.records
        if text in record.getMessage() and record.levelno >= logging.WARNING
    ]
