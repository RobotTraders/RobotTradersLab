from unittest.mock import Mock

from robottraderslab import Symbol
from robottraderslab.exchanges import PositionSnapshot
from robottraderslab.futures import FuturesAccount
from robottraderslab.planner import plan_sends
from robottraderslab.strategies import (
    AccountSnapshot,
    AccountSnapshots,
    BookKeeper,
    StrategyRequirements,
)
from robottraderslab_core.engine import execute_trading_actions, read_instruments
from robottraderslab_core.exchanges import OrderSide, PlacedOrder

BTC = Symbol.create("BTC/USDT:USDT")
RESTING_ENTRY_PRICE = 90.0


async def test_a_cycle_booking_no_exit_keeps_its_book(account, venue, requirements):
    bookkeeper = BookKeeper()
    entry = bookkeeper.add(account.long_entry(BTC, 1.0))
    resting = bookkeeper.add(
        account.long_entry(BTC, 1.0).limit(price=RESTING_ENTRY_PRICE), after=()
    )
    booked = bookkeeper.list_actions()

    await plan_sends(requirements, _flat(account), bookkeeper)

    assert bookkeeper.list_actions() == booked
    assert bookkeeper.list_actions()[0] is entry
    assert bookkeeper.declared_waits() == {resting.id: ()}
    venue.get_open_positions.assert_not_called()


async def test_an_exit_booked_after_an_entry_reaches_the_venue_first(
    account, venue, requirements, make_long_position
):
    venue.place_market_order.return_value = PlacedOrder(order_id="placed")
    bookkeeper = BookKeeper()
    bookkeeper.add(account.long_entry(BTC, 1.0))
    bookkeeper.add(account.long_exit(BTC, 1.0))

    await plan_sends(
        requirements, _holding(account, make_long_position(BTC, 1.0)), bookkeeper
    )
    await execute_trading_actions(bookkeeper.list_actions(), base_delay=0.0)

    assert [
        (call.kwargs["side"], call.kwargs["reduce_only"])
        for call in venue.place_market_order.await_args_list
    ] == [(OrderSide.SELL, True), (OrderSide.BUY, False)]


async def test_an_order_booked_after_another_accounts_exit_is_sent_behind_it(
    make_venue,
):
    placed: list[tuple[str, OrderSide]] = []
    first = FuturesAccount(_recording_venue(make_venue(), "first", placed), "first")
    second = FuturesAccount(_recording_venue(make_venue(), "second", placed), "second")
    requirements = StrategyRequirements()
    for each in (first, second):
        requirements.account.add(each, symbols=[BTC], positions=True)
    await read_instruments(requirements.account)
    bookkeeper = BookKeeper()
    bookkeeper.add(first.long_exit(BTC, 1.0, reduce_only=False), after=())
    second_exit = bookkeeper.add(
        second.long_exit(BTC, 1.0, reduce_only=False), after=()
    )
    bookkeeper.add(first.long_entry(BTC, 1.0), after=second_exit)

    await plan_sends(requirements, _flat(first, second), bookkeeper)
    await execute_trading_actions(bookkeeper.list_actions(), base_delay=0.0)

    assert placed.index(("second", OrderSide.SELL)) < placed.index(
        ("first", OrderSide.BUY)
    )


def _recording_venue(
    venue: Mock, name: str, placed: list[tuple[str, OrderSide]]
) -> Mock:
    def place(symbol: Symbol, side: OrderSide, *_: object, **__: object) -> PlacedOrder:
        placed.append((name, side))
        return PlacedOrder(order_id=f"{name}-{len(placed)}")

    venue.place_market_order.side_effect = place
    venue.get_open_positions.return_value = {}
    return venue


def _flat(*accounts: FuturesAccount) -> AccountSnapshots:
    return AccountSnapshots(
        {
            each.name: AccountSnapshot(
                account_name=each.name, positions={}, executions=[]
            )
            for each in accounts
        }
    )


def _holding(account: FuturesAccount, position: PositionSnapshot) -> AccountSnapshots:
    return AccountSnapshots(
        {
            account.name: AccountSnapshot(
                account_name=account.name,
                positions={position.symbol: position},
                executions=[],
            )
        }
    )
