import asyncio
import logging
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest

from robottraderslab import Symbol
from robottraderslab._internal import clean_removed_profiles
from robottraderslab.exchanges import (
    Execution,
    FuturesExchangeProtocol,
    OrderSide,
    PositionSide,
    PositionSnapshot,
    next_client_order_id,
)
from robottraderslab.futures import ClosePositionAction
from robottraderslab.strategies import (
    AccountSnapshot,
    AccountSnapshots,
    BookKeeper,
    OrderProtocol,
    StrategyRequirements,
)
from robottraderslab.strategies.futures import CancelOrderByIdAction
from robottraderslab_core.engine import (
    EXTERNAL_TAG,
    FLATTEN_TAG,
    name_process,
    next_client_order_id_of_no_bot,
)

ACCOUNT_NAME = "test"
DOGE = Symbol.create("DOGE/USDT:USDT")
BTC = Symbol.create("BTC/USDT:USDT")
LAUNCH = datetime(2026, 10, 22, 8, 0, tzinfo=UTC)
FILLED_AT = datetime(2026, 10, 20, tzinfo=UTC)
THIS_BOT = "impulse-kraken"
ANOTHER_BOT = "envelope-bitget"


class _Account:
    def __init__(self) -> None:
        self.name = ACCOUNT_NAME
        self.reads: list[str] = []
        self.longer_read: list[Execution] = []

    def cancel_order(self, symbol: Symbol, order_id: str) -> CancelOrderByIdAction:
        return CancelOrderByIdAction(
            exchange=Mock(spec=FuturesExchangeProtocol),
            symbol=symbol,
            order_id=order_id,
        )

    def _close_removed_position(self, symbol: Symbol) -> ClosePositionAction:
        return ClosePositionAction(
            exchange=Mock(spec=FuturesExchangeProtocol), symbol=symbol, tag="flatten"
        )

    async def _executions_since(
        self, since: datetime, symbols: object, **_: object
    ) -> list[Execution]:
        self.reads.append(since.date().isoformat())
        return self.longer_read


def _booked(bookkeeper: BookKeeper) -> list[tuple[str, ...]]:
    return [
        ("close", str(action.symbol), action.tag)
        if isinstance(action, ClosePositionAction)
        else ("cancel", str(action.symbol), action.order_id)
        for action in bookkeeper.list_actions()
    ]


@pytest.fixture
def account() -> _Account:
    return _Account()


@pytest.fixture
def own_id() -> str:
    name_process(THIS_BOT, LAUNCH)
    return next_client_order_id("1h-alpha")


@pytest.fixture
def other_bot_id() -> str:
    name_process(ANOTHER_BOT, LAUNCH)
    identifier = next_client_order_id("1h-alpha")
    name_process(THIS_BOT, LAUNCH)
    return identifier


def _order(order_id: str, symbol: Symbol, client_order_id: str) -> Mock:
    order = Mock(spec=OrderProtocol)
    order.order_id = order_id
    order.symbol = symbol
    order.client_order_id = client_order_id
    return order


def _position(symbol: Symbol, quantity: float) -> PositionSnapshot:
    return PositionSnapshot(
        symbol=symbol,
        side=PositionSide.LONG,
        quantity=quantity,
        average_entry_price=100.0,
        entry_time=FILLED_AT,
        leverage=1.0,
        liquidation_price=0.0,
        stop_loss_price=None,
        take_profit_price=None,
    )


def _fill(symbol: Symbol, quantity: float, client_order_id: str) -> Execution:
    return Execution(
        execution_id=f"{symbol}-{quantity}-{client_order_id}",
        order_id="order",
        symbol=symbol,
        side=OrderSide.BUY,
        price=100.0,
        quantity=quantity,
        timestamp=FILLED_AT,
        client_order_id=client_order_id,
    )


def _filled_after(fill: Execution, hours: int, side: OrderSide) -> Execution:
    return replace(fill, side=side, timestamp=FILLED_AT + timedelta(hours=hours))


def _closing_later(fill: Execution) -> Execution:
    return _filled_after(fill, 1, OrderSide.SELL)


def _external_close_id_of_another_bot() -> str:
    name_process(ANOTHER_BOT, LAUNCH)
    identifier = next_client_order_id(EXTERNAL_TAG)
    name_process(THIS_BOT, LAUNCH)
    return identifier


def _flatten_close_of_no_bot(symbol: Symbol, quantity: float) -> Execution:
    return _closing_later(
        _fill(symbol, quantity, next_client_order_id_of_no_bot(FLATTEN_TAG))
    )


def _clean(
    account: _Account,
    *,
    positions: dict[Symbol, PositionSnapshot],
    orders: list[Mock],
    executions: list[Execution],
    clean: bool = True,
    declares_orders: bool = True,
    declared: Symbol = BTC,
    sitting_out: tuple[Symbol, ...] = (),
) -> BookKeeper:
    bookkeeper = BookKeeper()
    requirements = StrategyRequirements().account
    requirements.add(
        account, symbols=(declared,), positions=True, open_orders=declares_orders
    )
    snapshots = AccountSnapshots(
        {
            ACCOUNT_NAME: AccountSnapshot(
                account_name=ACCOUNT_NAME,
                positions=positions,
                open_orders=orders,
                executions=executions,
            )
        }
    )
    asyncio.run(
        clean_removed_profiles(
            requirements,
            snapshots,
            bookkeeper,
            sitting_out=sitting_out,
            clean=clean,
            max_attempts=1,
            base_delay=0.0,
        )
    )
    return bookkeeper


def test_a_removed_profiles_position_is_closed_before_its_orders_are_cancelled(
    account, own_id, caplog
):
    rungs = [_order(f"rung-{number}", DOGE, own_id) for number in (1, 2, 3)]

    with caplog.at_level(logging.WARNING):
        bookkeeper = _clean(
            account,
            positions={DOGE: _position(DOGE, 40.0)},
            orders=rungs,
            executions=[_fill(DOGE, 40.0, own_id)],
        )

    assert _booked(bookkeeper) == [
        ("close", str(DOGE), "flatten"),
        ("cancel", str(DOGE), "rung-1"),
        ("cancel", str(DOGE), "rung-2"),
        ("cancel", str(DOGE), "rung-3"),
    ]
    assert str(DOGE) in caplog.text
    assert "closing +40" in caplog.text
    assert "rung-1, rung-2, rung-3" in caplog.text


def test_a_position_the_bots_fills_do_not_explain_is_left_and_its_rung_cancelled(
    account, own_id, caplog
):
    with caplog.at_level(logging.WARNING):
        bookkeeper = _clean(
            account,
            positions={DOGE: _position(DOGE, 40.0)},
            orders=[_order("rung", DOGE, own_id)],
            executions=[_fill(DOGE, 10.0, own_id)],
        )

    assert _booked(bookkeeper) == [("cancel", str(DOGE), "rung")]
    assert "do not explain" in caplog.text


def test_another_bots_orders_on_the_symbol_are_left(
    account, own_id, other_bot_id, caplog
):
    with caplog.at_level(logging.INFO):
        bookkeeper = _clean(
            account,
            positions={},
            orders=[
                _order("mine", DOGE, own_id),
                _order("theirs", DOGE, other_bot_id),
            ],
            executions=[],
        )

    assert _booked(bookkeeper) == [("cancel", str(DOGE), "mine")]
    assert "not placed by this bot" in caplog.text


def test_a_flatten_close_placed_for_no_bot_leaves_its_symbol_unread(
    account, other_bot_id, caplog
):
    name_process(THIS_BOT, LAUNCH)
    flatten_close_id = next_client_order_id_of_no_bot(FLATTEN_TAG)

    with caplog.at_level(logging.INFO):
        bookkeeper = _clean(
            account,
            positions={DOGE: _position(DOGE, 40.0)},
            orders=[_order("theirs", DOGE, other_bot_id)],
            executions=[_fill(DOGE, 40.0, flatten_close_id)],
        )

    assert _booked(bookkeeper) == []
    assert account.reads == []
    assert caplog.records == []


def test_fills_before_a_flatten_the_bot_did_not_place_explain_no_position(
    account, own_id
):
    bookkeeper = _clean(
        account,
        positions={DOGE: _position(DOGE, 40.0)},
        orders=[],
        executions=[_fill(DOGE, 40.0, own_id), _flatten_close_of_no_bot(DOGE, 40.0)],
    )

    assert _booked(bookkeeper) == []


def test_fills_after_a_flatten_the_bot_did_not_place_explain_a_position(
    account, own_id
):
    reopening = replace(
        _fill(DOGE, 10.0, own_id), timestamp=FILLED_AT + timedelta(hours=2)
    )

    bookkeeper = _clean(
        account,
        positions={DOGE: _position(DOGE, 10.0)},
        orders=[],
        executions=[
            _fill(DOGE, 40.0, own_id),
            _flatten_close_of_no_bot(DOGE, 40.0),
            reopening,
        ],
    )

    assert _booked(bookkeeper) == [("close", str(DOGE), "flatten")]


def test_fills_before_another_bots_external_close_explain_no_position(account, own_id):
    external_close = _closing_later(
        _fill(DOGE, 40.0, _external_close_id_of_another_bot())
    )

    bookkeeper = _clean(
        account,
        positions={DOGE: _position(DOGE, 40.0)},
        orders=[],
        executions=[_fill(DOGE, 40.0, own_id), external_close],
    )

    assert _booked(bookkeeper) == []


def test_the_bots_own_external_close_is_none_of_the_fills_its_position_adds_up_from(
    account, own_id
):
    external_close = _closing_later(
        _fill(DOGE, 60.0, next_client_order_id(EXTERNAL_TAG))
    )

    bookkeeper = _clean(
        account,
        positions={DOGE: _position(DOGE, 40.0)},
        orders=[],
        executions=[_fill(DOGE, 40.0, own_id), external_close],
    )

    assert _booked(bookkeeper) == [("close", str(DOGE), "flatten")]


def test_a_position_reopened_after_a_hand_closed_the_bots_is_left(account, own_id):
    hand_close = _closing_later(_fill(DOGE, 40.0, "by-hand-1"))
    hand_reopening = _filled_after(_fill(DOGE, 40.0, "by-hand-2"), 2, OrderSide.BUY)

    bookkeeper = _clean(
        account,
        positions={DOGE: _position(DOGE, 40.0)},
        orders=[],
        executions=[_fill(DOGE, 40.0, own_id), hand_close, hand_reopening],
    )

    assert _booked(bookkeeper) == []
    assert account.reads == []


def test_a_short_another_party_holds_past_the_bots_own_exit_is_left(account, own_id):
    hand_short = _filled_after(_fill(DOGE, 3.0, "by-hand"), 0, OrderSide.SELL)
    own_entry = _filled_after(_fill(DOGE, 5.0, own_id), 1, OrderSide.BUY)
    own_exit = _filled_after(_fill(DOGE, 5.0, own_id), 2, OrderSide.SELL)
    short = replace(_position(DOGE, 3.0), side=PositionSide.SHORT)

    bookkeeper = _clean(
        account,
        positions={DOGE: short},
        orders=[],
        executions=[hand_short, own_entry, own_exit],
    )

    assert _booked(bookkeeper) == []


def test_another_partys_fill_booked_first_in_the_bots_millisecond_gives_it_nothing(
    account, own_id
):
    own_entry = _fill(DOGE, 5.0, own_id)
    their_entry = replace(
        _filled_after(_fill(DOGE, 4.0, "theirs"), 1, OrderSide.SELL), execution_id="a"
    )
    own_exit = replace(
        _filled_after(_fill(DOGE, 5.0, own_id), 1, OrderSide.SELL), execution_id="b"
    )
    short = replace(_position(DOGE, 4.0), side=PositionSide.SHORT)

    bookkeeper = _clean(
        account,
        positions={DOGE: short},
        orders=[],
        executions=[own_entry, own_exit, their_entry],
    )

    assert _booked(bookkeeper) == []


def test_a_position_older_than_the_window_is_read_when_the_windows_fills_add_up_to_nothing(
    account, own_id
):
    account.longer_read = [_fill(DOGE, 40.0, own_id)]
    own_entry = _filled_after(_fill(DOGE, 10.0, own_id), 1, OrderSide.BUY)
    own_exit = _filled_after(_fill(DOGE, 10.0, own_id), 2, OrderSide.SELL)

    bookkeeper = _clean(
        account,
        positions={DOGE: _position(DOGE, 40.0)},
        orders=[],
        executions=[own_entry, own_exit],
    )

    assert _booked(bookkeeper) == [("close", str(DOGE), "flatten")]


def test_what_a_partly_filled_flatten_leaves_is_left_without_a_line(
    account, own_id, caplog
):
    with caplog.at_level(logging.INFO):
        bookkeeper = _clean(
            account,
            positions={DOGE: _position(DOGE, 10.0)},
            orders=[],
            executions=[
                _fill(DOGE, 40.0, own_id),
                _flatten_close_of_no_bot(DOGE, 30.0),
            ],
        )

    assert _booked(bookkeeper) == []
    assert caplog.records == []


def test_the_bots_own_cleanup_close_adds_to_what_its_fills_add_up_to(account, own_id):
    own_partial_close = _closing_later(
        _fill(DOGE, 30.0, next_client_order_id(FLATTEN_TAG))
    )

    bookkeeper = _clean(
        account,
        positions={DOGE: _position(DOGE, 10.0)},
        orders=[],
        executions=[_fill(DOGE, 40.0, own_id), own_partial_close],
    )

    assert _booked(bookkeeper) == [("close", str(DOGE), "flatten")]


def test_a_symbol_the_bot_never_touched_is_left_without_a_read(account, other_bot_id):
    bookkeeper = _clean(
        account,
        positions={DOGE: _position(DOGE, 40.0)},
        orders=[_order("theirs", DOGE, other_bot_id)],
        executions=[_fill(DOGE, 40.0, other_bot_id)],
    )

    assert _booked(bookkeeper) == []
    assert account.reads == []


def test_a_symbol_typed_over_with_another_listed_contract_is_cleaned(
    account, own_id, caplog
):
    with caplog.at_level(logging.WARNING):
        bookkeeper = _clean(
            account,
            positions={BTC: _position(BTC, 1.0)},
            orders=[_order("rung", BTC, own_id)],
            executions=[_fill(BTC, 1.0, own_id)],
            declared=Symbol.create("BTC/USDC:USDC"),
        )

    assert _booked(bookkeeper) == [
        ("close", str(BTC), "flatten"),
        ("cancel", str(BTC), "rung"),
    ]
    assert str(BTC) in caplog.text


def test_a_declared_symbol_is_not_cleaned(account, own_id):
    bookkeeper = _clean(
        account,
        positions={BTC: _position(BTC, 1.0)},
        orders=[_order("rung", BTC, own_id)],
        executions=[_fill(BTC, 1.0, own_id)],
    )

    assert _booked(bookkeeper) == []


def test_the_key_off_names_what_would_be_cleaned_and_books_nothing(
    account, own_id, caplog
):
    with caplog.at_level(logging.WARNING):
        bookkeeper = _clean(
            account,
            positions={DOGE: _position(DOGE, 40.0)},
            orders=[_order("rung", DOGE, own_id)],
            executions=[_fill(DOGE, 40.0, own_id)],
            clean=False,
        )

    assert _booked(bookkeeper) == []
    assert "would close +40" in caplog.text


def test_a_position_older_than_the_window_is_explained_by_the_longer_read(
    account, own_id
):
    account.longer_read = [_fill(DOGE, 40.0, own_id)]

    bookkeeper = _clean(
        account,
        positions={DOGE: _position(DOGE, 40.0)},
        orders=[_order("rung", DOGE, own_id)],
        executions=[],
    )

    assert _booked(bookkeeper) == [
        ("close", str(DOGE), "flatten"),
        ("cancel", str(DOGE), "rung"),
    ]
    read_from = datetime.fromisoformat(account.reads[0]).date()
    assert read_from <= (datetime.now(UTC) - timedelta(days=89)).date()


def test_an_account_declaring_no_open_orders_is_not_searched(account, own_id):
    bookkeeper = _clean(
        account,
        positions={DOGE: _position(DOGE, 40.0)},
        orders=[],
        executions=[_fill(DOGE, 40.0, own_id)],
        declares_orders=False,
    )

    assert _booked(bookkeeper) == []


def test_the_symbol_of_a_profile_sitting_out_is_left_as_it_stands(account, own_id):
    bookkeeper = _clean(
        account,
        positions={DOGE: _position(DOGE, 40.0)},
        orders=[_order("rung", DOGE, own_id)],
        executions=[_fill(DOGE, 40.0, own_id)],
        sitting_out=(DOGE,),
    )

    assert _booked(bookkeeper) == []
    assert account.reads == []


def test_a_symbol_no_profile_sitting_out_names_is_still_cleaned(account, own_id):
    bookkeeper = _clean(
        account,
        positions={DOGE: _position(DOGE, 40.0)},
        orders=[_order("rung", DOGE, own_id)],
        executions=[_fill(DOGE, 40.0, own_id)],
        sitting_out=(BTC,),
    )

    assert _booked(bookkeeper) == [
        ("close", str(DOGE), "flatten"),
        ("cancel", str(DOGE), "rung"),
    ]
