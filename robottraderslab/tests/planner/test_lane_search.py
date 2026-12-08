from dataclasses import replace

import pytest

from robottraderslab import Symbol
from robottraderslab.futures import FuturesAccount
from robottraderslab.planner.lane_order import LaneKind, LaneOrder
from robottraderslab.planner.lane_search import as_step, best_move, is_cut
from robottraderslab.planner.ledger import Ledger
from robottraderslab.strategies import StrategyRequirements
from robottraderslab_core.engine import read_instruments, to_quantity, to_step_count
from robottraderslab_core.exchanges import OrderSide

BTC = Symbol.create("BTC/USDT:USDT")
ETH = Symbol.create("ETH/USDT:USDT")
SOL = Symbol.create("SOL/USDT:USDT")
CAPPED = True
PLAIN = False
NEVER_SENT_PAST_THE_LIMIT = 8
NEVER_SENT_INDEX = 99
TAKE_PROFIT_PRICE = 110.0
MEAN_ANSWER_HELD = -2.0


@pytest.fixture
async def requirements_of_three_symbols(
    account: FuturesAccount,
) -> StrategyRequirements:
    requirements = StrategyRequirements()
    requirements.account.add(account, symbols=[BTC, ETH, SOL], positions=True)
    await read_instruments(requirements.account)
    return requirements


def test_an_exit_with_no_room_waits_for_the_entry_that_gives_it_some(
    account, requirements
):
    orders = _booked(
        account,
        [
            (LaneKind.EXIT, BTC, OrderSide.BUY, 1.0, "1d-a", CAPPED),
            (LaneKind.ENTRY, BTC, OrderSide.SELL, 2.0, "1d-c", PLAIN),
        ],
    )

    move = best_move(orders, {BTC: Ledger(0)}, orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-c", 2.0, PLAIN)


def test_an_exit_with_no_room_and_no_order_left_to_give_it_some_is_cut(
    account, requirements
):
    orders = _booked(
        account, [(LaneKind.EXIT, BTC, OrderSide.BUY, 1.0, "1d-a", CAPPED)]
    )

    move = best_move(orders, {BTC: Ledger(0)}, orders)

    assert move is not None
    assert is_cut(move)


@pytest.mark.parametrize(
    ("booked", "first"),
    [
        pytest.param(
            [
                (LaneKind.EXIT, BTC, OrderSide.SELL, 1.0, "1d-a", PLAIN),
                (LaneKind.EXIT, BTC, OrderSide.SELL, 1.0, "1d-d", CAPPED),
            ],
            "1d-d",
            id="a capped exit before an uncapped one",
        ),
        pytest.param(
            [
                (LaneKind.EXIT, BTC, OrderSide.SELL, 1.0, "1d-c", CAPPED),
                (LaneKind.EXIT, BTC, OrderSide.SELL, 1.0, "1d-a", CAPPED),
            ],
            "1d-a",
            id="the earlier tag among capped exits",
        ),
    ],
)
def test_the_room_on_tied_totals(account, requirements, booked, first):
    orders = _booked(account, booked)

    move = best_move(orders, {BTC: Ledger(to_step_count(2.0))}, orders)

    assert move is not None
    assert _sent(move, orders)[0] == first


def test_an_entry_goes_ahead_of_a_plain_part_when_its_worst_answer_delivers_as_much(
    account, requirements
):
    orders = _booked(
        account,
        [
            (LaneKind.EXIT, BTC, OrderSide.SELL, 1.0, "1d-a", PLAIN),
            (LaneKind.ENTRY, BTC, OrderSide.BUY, 2.0, "1d-c", PLAIN),
        ],
    )

    move = best_move(orders, {BTC: Ledger(0)}, orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-c", 2.0, PLAIN)


def test_an_entry_whose_worst_answer_delivers_less_waits_behind_the_plain_part(
    account, requirements
):
    orders = _booked(
        account,
        [
            (LaneKind.EXIT, BTC, OrderSide.SELL, 1.0, "1d-a", PLAIN),
            (LaneKind.EXIT, BTC, OrderSide.BUY, 1.0, "1d-b", CAPPED),
            (LaneKind.ENTRY, BTC, OrderSide.BUY, 2.0, "1d-c", PLAIN),
        ],
    )

    move = best_move(orders, {BTC: Ledger(0)}, orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-a", 1.0, PLAIN)


def test_an_order_booked_as_no_exit_leaves_the_room_of_an_exit_waiting_on_it(
    account, requirements
):
    flagged = replace(
        account.short_entry(BTC, 2.0).tag("1d-a").build(), reduce_only=True
    )
    entry = LaneOrder(
        flagged, 0, LaneKind.EXIT, capped=True, residual=to_step_count(2.0)
    )
    (waiting,) = _booked(
        account, [(LaneKind.EXIT, BTC, OrderSide.SELL, 2.0, "1d-e", CAPPED)]
    )
    waiting.waits_on.append(entry)
    orders = [entry, waiting]

    move = best_move(orders, {BTC: Ledger(to_step_count(3.0))}, orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-a", 1.0, True)


def test_a_market_exit_goes_before_a_resting_exit_it_would_leave_nothing_to_hold(
    account, requirements
):
    (market_exit,) = _booked(
        account, [(LaneKind.EXIT, BTC, OrderSide.SELL, 2.0, "1d-b", CAPPED)]
    )
    take_profit = LaneOrder(
        account.long_exit(BTC, 1.0).limit(TAKE_PROFIT_PRICE).tag("1d-a").build(),
        1,
        LaneKind.RESTING,
    )
    orders = [market_exit, take_profit]

    move = best_move(orders, {BTC: Ledger(to_step_count(2.0))}, orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-b", 2.0, True)


def test_a_step_sent_at_market_outweighs_a_step_that_rests(account, requirements):
    (market_exit,) = _booked(
        account, [(LaneKind.EXIT, BTC, OrderSide.SELL, 1.0, "1d-b", CAPPED)]
    )
    take_profit = LaneOrder(
        account.long_exit(BTC, 2.0).limit(TAKE_PROFIT_PRICE).tag("1d-a").build(),
        1,
        LaneKind.RESTING,
    )
    orders = [market_exit, take_profit]

    move = best_move(orders, {BTC: Ledger(to_step_count(1.0))}, orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-b", 1.0, True)


def test_a_resting_exit_waits_for_an_entry_that_would_leave_it_resting_on_nothing(
    account, requirements
):
    (entry,) = _booked(
        account, [(LaneKind.ENTRY, BTC, OrderSide.SELL, 2.0, "1d-b", PLAIN)]
    )
    take_profit = LaneOrder(
        account.long_exit(BTC, 3.0).limit(TAKE_PROFIT_PRICE).tag("1d-a").build(),
        1,
        LaneKind.RESTING,
    )
    orders = [entry, take_profit]

    move = best_move(orders, {BTC: Ledger(to_step_count(3.0))}, orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-b", 2.0, PLAIN)


def test_a_resting_exit_an_exit_waits_on_rests_before_an_exit_with_no_room_is_cut(
    account, requirements
):
    (roomless,) = _booked(
        account, [(LaneKind.EXIT, BTC, OrderSide.SELL, 2.0, "1d-e", CAPPED)]
    )
    take_profit = LaneOrder(
        account.short_exit(BTC, 1.0).limit(90.0).tag("1d-a").build(),
        1,
        LaneKind.RESTING,
    )
    (waiting,) = _booked(
        account, [(LaneKind.EXIT, BTC, OrderSide.BUY, 1.0, "1d-a", PLAIN)]
    )
    waiting.waits_on.append(take_profit)
    orders = [roomless, take_profit, waiting]

    move = best_move(orders, {BTC: Ledger(0)}, orders)

    assert move is not None
    assert as_step(move, orders)[0] is take_profit


def test_a_resting_exit_rests_what_the_position_holds_for_it(account, requirements):
    take_profit = LaneOrder(
        account.long_exit(BTC, 2.0).limit(TAKE_PROFIT_PRICE).tag("1d-a").build(),
        0,
        LaneKind.RESTING,
    )
    orders = [take_profit]

    move = best_move(orders, {BTC: Ledger(to_step_count(1.0))}, orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-a", 1.0, True)


def test_a_resting_exit_on_an_unread_position_rests_whole(account, requirements):
    take_profit = LaneOrder(
        account.long_exit(BTC, 2.0).limit(TAKE_PROFIT_PRICE).tag("1d-a").build(),
        0,
        LaneKind.RESTING,
    )
    orders = [take_profit]

    move = best_move(orders, {BTC: Ledger(None)}, orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-a", 2.0, True)


def test_of_two_resting_exits_that_fit_the_earlier_tag_rests_first(
    account, requirements
):
    orders = [
        LaneOrder(
            account.long_exit(BTC, 1.0).limit(TAKE_PROFIT_PRICE).tag(tag).build(),
            index,
            LaneKind.RESTING,
        )
        for index, tag in enumerate(("1d-b", "1d-a"))
    ]

    move = best_move(orders, {BTC: Ledger(to_step_count(2.0))}, orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-a", 1.0, True)


def test_an_entry_that_is_no_market_order_is_refused(account, requirements):
    resting_entry = account.long_entry(BTC, 1.0).limit(90.0).tag("1d-a").build()
    orders = [LaneOrder(resting_entry, 0, LaneKind.ENTRY)]

    with pytest.raises(TypeError):
        best_move(orders, {BTC: Ledger(0)}, orders)


def test_orders_on_another_symbol_leave_a_symbols_search_whole(account, requirements):
    orders = [*_mean_answer_trio(account, BTC), *_never_sent(account, ETH)]

    move = best_move(orders, _mean_answer_ledgers(), orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-a", 3.0, PLAIN)


def test_past_the_orders_searched_the_first_move_in_the_tie_order_goes(
    account, requirements
):
    orders = [*_mean_answer_trio(account, BTC), *_never_sent(account, BTC)]

    move = best_move(orders, _mean_answer_ledgers(), orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-b", 1.0, True)


def test_a_wait_across_symbols_counts_both_symbols_in_one_search(account, requirements):
    trio = _mean_answer_trio(account, BTC)
    padding = _never_sent(account, ETH)
    padding[0].waits_on.append(trio[2])
    orders = [*trio, *padding]

    move = best_move(orders, _mean_answer_ledgers(), orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-b", 1.0, True)


def test_a_batch_across_symbols_counts_both_symbols_in_one_search(
    account, requirements
):
    trio = _mean_answer_trio(account, BTC)
    padding = _never_sent(account, ETH)
    batch = account.place_orders(
        [account.long_exit(BTC, 2.0), account.long_entry(ETH, 1.0)]
    )
    trio[2].batch = batch
    padding[0].batch = batch
    orders = [*trio, *padding]

    move = best_move(orders, _mean_answer_ledgers(), orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-b", 1.0, True)


def test_a_wait_chained_through_a_shared_symbol_counts_in_one_search(
    account, requirements
):
    trio = _mean_answer_trio(account, BTC)
    linking = LaneOrder(
        account.long_entry(ETH, 1.0).tag("1d-e").build(),
        NEVER_SENT_INDEX,
        LaneKind.ENTRY,
    )
    linking.waits_on.append(trio[2])
    orders = [*trio, linking, *_never_sent(account, ETH)]

    move = best_move(orders, _mean_answer_ledgers(), orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-b", 1.0, True)


def test_three_symbols_of_six_orders_each_are_each_searched_whole(
    account, requirements_of_three_symbols
):
    btc = [*_mean_answer_trio(account, BTC), *_never_sent(account, BTC, 3)]
    eth = [*_mean_answer_trio(account, ETH), *_never_sent(account, ETH, 3)]
    sol = [*_mean_answer_trio(account, SOL), *_never_sent(account, SOL, 3)]
    orders = [*btc, *eth, *sol]
    held = to_step_count(MEAN_ANSWER_HELD)

    move = best_move(
        orders, {BTC: Ledger(held), ETH: Ledger(held), SOL: Ledger(held)}, orders
    )

    assert move is not None
    assert as_step(move, orders)[0] is btc[0]


def test_past_the_states_weighed_the_first_move_in_the_tie_order_goes(
    account, requirements
):
    orders = _booked(
        account,
        [
            (LaneKind.EXIT, BTC, OrderSide.SELL, 3.0, "1d-a", CAPPED),
            (LaneKind.EXIT, BTC, OrderSide.BUY, 3.0, "1d-b", CAPPED),
            (LaneKind.EXIT, BTC, OrderSide.SELL, 2.0, "1d-c", PLAIN),
            (LaneKind.EXIT, BTC, OrderSide.BUY, 2.0, "1d-d", PLAIN),
            (LaneKind.ENTRY, BTC, OrderSide.BUY, 3.0, "1d-e", PLAIN),
            (LaneKind.ENTRY, BTC, OrderSide.SELL, 3.0, "1d-e", PLAIN),
            (LaneKind.ENTRY, BTC, OrderSide.SELL, 3.0, "1d-a", PLAIN),
            (LaneKind.ENTRY, BTC, OrderSide.BUY, 3.0, "1d-b", PLAIN),
            (LaneKind.ENTRY, BTC, OrderSide.SELL, 3.0, "1d-c", PLAIN),
        ],
    )

    move = best_move(orders, {BTC: Ledger(0)}, orders)

    assert move is not None
    assert as_step(move, orders)[0] is orders[6]


def test_past_the_bound_an_entry_no_capped_exit_needs_room_from_goes_first(
    account, requirements
):
    orders = [
        *_booked(
            account,
            [
                (LaneKind.EXIT, BTC, OrderSide.SELL, 1.0, "1d-a", PLAIN),
                (LaneKind.ENTRY, BTC, OrderSide.BUY, 2.0, "1d-c", PLAIN),
            ],
        ),
        *_never_sent(account, BTC),
    ]

    move = best_move(orders, {BTC: Ledger(0)}, orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-c", 2.0, PLAIN)


def test_past_the_bound_an_entry_taking_room_goes_behind_the_plain_part(
    account, requirements
):
    orders = [
        *_booked(
            account,
            [
                (LaneKind.EXIT, BTC, OrderSide.SELL, 1.0, "1d-a", PLAIN),
                (LaneKind.EXIT, BTC, OrderSide.BUY, 1.0, "1d-b", CAPPED),
                (LaneKind.ENTRY, BTC, OrderSide.BUY, 2.0, "1d-c", PLAIN),
                (LaneKind.ENTRY, BTC, OrderSide.SELL, 1.0, "1d-d", PLAIN),
            ],
        ),
        *_never_sent(account, BTC),
    ]

    move = best_move(orders, {BTC: Ledger(0)}, orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-a", 1.0, PLAIN)


def test_past_the_bound_a_plain_part_goes_before_the_other_sides_entry(
    account, requirements
):
    orders = [
        *_booked(
            account,
            [
                (LaneKind.EXIT, BTC, OrderSide.SELL, 1.0, "1d-a", PLAIN),
                (LaneKind.EXIT, BTC, OrderSide.SELL, 1.0, "1d-b", CAPPED),
                (LaneKind.ENTRY, BTC, OrderSide.BUY, 1.0, "1d-c", PLAIN),
            ],
        ),
        *_never_sent(account, BTC),
    ]

    move = best_move(orders, {BTC: Ledger(to_step_count(-5.0))}, orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-a", 1.0, PLAIN)


def test_past_the_bound_an_entry_taking_room_goes_behind_the_other_sides_entry(
    account, requirements
):
    orders = [
        *_booked(
            account,
            [
                (LaneKind.EXIT, BTC, OrderSide.SELL, 1.0, "1d-a", CAPPED),
                (LaneKind.EXIT, BTC, OrderSide.BUY, 1.0, "1d-b", CAPPED),
                (LaneKind.ENTRY, BTC, OrderSide.BUY, 2.0, "1d-c", PLAIN),
                (LaneKind.ENTRY, BTC, OrderSide.SELL, 2.0, "1d-d", PLAIN),
            ],
        ),
        *_never_sent(account, BTC),
    ]

    move = best_move(orders, {BTC: Ledger(0)}, orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-d", 2.0, PLAIN)


def test_past_the_bound_an_entry_within_what_the_other_sides_exits_take_goes_first(
    account, requirements
):
    orders = [
        *_booked(
            account,
            [
                (LaneKind.EXIT, BTC, OrderSide.SELL, 1.0, "1d-a", CAPPED),
                (LaneKind.EXIT, BTC, OrderSide.BUY, 1.0, "1d-b", CAPPED),
                (LaneKind.ENTRY, BTC, OrderSide.BUY, 1.0, "1d-c", PLAIN),
                (LaneKind.ENTRY, BTC, OrderSide.SELL, 2.0, "1d-d", PLAIN),
            ],
        ),
        *_never_sent(account, BTC),
    ]

    move = best_move(orders, {BTC: Ledger(0)}, orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-c", 1.0, PLAIN)


def test_past_the_bound_an_entry_the_plain_parts_give_room_back_for_goes_first(
    account, requirements
):
    orders = [
        *_booked(
            account,
            [
                (LaneKind.EXIT, BTC, OrderSide.SELL, 2.0, "1d-a", PLAIN),
                (LaneKind.EXIT, BTC, OrderSide.BUY, 1.0, "1d-b", CAPPED),
                (LaneKind.ENTRY, BTC, OrderSide.BUY, 2.0, "1d-c", PLAIN),
                (LaneKind.EXIT, BTC, OrderSide.SELL, 1.0, "1d-e", CAPPED),
            ],
        ),
        *_never_sent(account, BTC),
    ]

    move = best_move(orders, {BTC: Ledger(0)}, orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-c", 2.0, PLAIN)


def test_past_the_bound_a_reduce_only_piece_goes_before_a_plain_part_giving_room(
    account, requirements
):
    orders = [
        *_booked(
            account,
            [
                (LaneKind.EXIT, BTC, OrderSide.SELL, 2.0, "1d-a", CAPPED),
                (LaneKind.EXIT, BTC, OrderSide.BUY, 1.0, "1d-b", PLAIN),
            ],
        ),
        *_never_sent(account, BTC),
    ]

    move = best_move(orders, {BTC: Ledger(to_step_count(1.0))}, orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-a", 1.0, True)


def test_past_the_bound_a_capped_exit_waiting_on_the_entry_lets_it_go(
    account, requirements
):
    booked = _booked(
        account,
        [
            (LaneKind.EXIT, BTC, OrderSide.SELL, 1.0, "1d-a", PLAIN),
            (LaneKind.EXIT, BTC, OrderSide.BUY, 1.0, "1d-b", CAPPED),
            (LaneKind.ENTRY, BTC, OrderSide.BUY, 2.0, "1d-c", PLAIN),
        ],
    )
    booked[1].waits_on.append(booked[2])
    orders = [*booked, *_never_sent(account, BTC)]

    move = best_move(orders, {BTC: Ledger(0)}, orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-c", 2.0, PLAIN)


def test_an_entry_goes_ahead_of_a_piece_when_its_answers_deliver_more_on_the_mean(
    account, requirements
):
    orders = _booked(
        account,
        [
            (LaneKind.ENTRY, BTC, OrderSide.BUY, 3.0, "1d-a", PLAIN),
            (LaneKind.EXIT, BTC, OrderSide.BUY, 1.0, "1d-b", PLAIN),
            (LaneKind.EXIT, BTC, OrderSide.SELL, 2.0, "1d-c", CAPPED),
        ],
    )

    move = best_move(orders, {BTC: Ledger(to_step_count(-2.0))}, orders)

    assert move is not None
    assert _sent(move, orders) == ("1d-a", 3.0, PLAIN)


def _mean_answer_trio(account: FuturesAccount, symbol: Symbol) -> list[LaneOrder]:
    return _booked(
        account,
        [
            (LaneKind.ENTRY, symbol, OrderSide.BUY, 3.0, "1d-a", PLAIN),
            (LaneKind.EXIT, symbol, OrderSide.BUY, 1.0, "1d-b", PLAIN),
            (LaneKind.EXIT, symbol, OrderSide.SELL, 2.0, "1d-c", CAPPED),
        ],
    )


def _mean_answer_ledgers() -> dict[Symbol, Ledger]:
    return {BTC: Ledger(to_step_count(MEAN_ANSWER_HELD)), ETH: Ledger(0)}


def _never_sent(
    account: FuturesAccount, symbol: Symbol, count: int = NEVER_SENT_PAST_THE_LIMIT
) -> list[LaneOrder]:
    padding = [
        LaneOrder(
            account.long_entry(symbol, 1.0).tag("1d-e").build(),
            NEVER_SENT_INDEX,
            LaneKind.ENTRY,
        )
        for _ in range(count)
    ]
    close = LaneOrder(
        account.close_position(symbol).build(), NEVER_SENT_INDEX, LaneKind.CLOSE
    )
    close.waits_on.append(padding[0])
    for waiting in padding:
        waiting.waits_on.append(close)
    return [*padding, close]


def _booked(
    account: FuturesAccount,
    booked: list[tuple[LaneKind, Symbol, OrderSide, float, str, bool]],
) -> list[LaneOrder]:
    return [_booked_order(account, *order, index) for index, order in enumerate(booked)]


def _booked_order(
    account: FuturesAccount,
    kind: LaneKind,
    symbol: Symbol,
    side: OrderSide,
    quantity: float,
    tag: str,
    capped: bool,
    index: int,
) -> LaneOrder:
    if kind is LaneKind.ENTRY:
        entry = account.long_entry if side is OrderSide.BUY else account.short_entry
        return LaneOrder(entry(symbol, quantity).tag(tag).build(), index, kind)
    exit_order = account.short_exit if side is OrderSide.BUY else account.long_exit
    return LaneOrder(
        exit_order(symbol, quantity, reduce_only=capped).tag(tag).build(),
        index,
        kind,
        capped=capped,
        residual=to_step_count(quantity),
    )


def _sent(
    move: tuple[int, int, int, bool], orders: list[LaneOrder]
) -> tuple[str | None, float, bool]:
    order, steps, reduce_only = as_step(move, orders)
    return (order.booked.tag, to_quantity(steps), reduce_only)
