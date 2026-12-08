import asyncio
from collections.abc import Callable
from datetime import datetime
from unittest.mock import Mock

import pytest

from robottraderslab import Symbol
from robottraderslab.exceptions import (
    BotCriticalError,
    ExchangeRecoverableError,
    ExchangeTransientError,
    SymbolNotListedError,
)
from robottraderslab.exchanges import (
    Balance,
    Execution,
    MarginMode,
    OrderSide,
    OrderType,
    PositionSide,
    PositionSnapshot,
)
from robottraderslab.futures import FuturesAccount
from robottraderslab.strategies import TrackedPosition
from robottraderslab_core.engine import (
    BASE_DELAY_SECONDS,
    MAX_ATTEMPTS,
    AccountRequirement,
)
from robottraderslab_core.futures import (
    BatchableOrderAction,
    CancelOrderByIdAction,
    CancelOrdersForSymbolAction,
    SetLeverageAction,
    SetMarginModeAction,
    UpdatePositionStopLossAction,
    UpdatePositionTakeProfitAction,
)
from robottraderslab_core.strategies import AccountSnapshot

BTCUSDT = Symbol.create("BTC/USDT:USDT")
ETHUSDT = Symbol.create("ETH/USDT:USDT")
BTCUSD_SETTLED_IN_USDT = Symbol.create("BTC/USD:USDT")
WINDOW_START = datetime(2026, 5, 1)


def _execution(
    execution_id: str,
    side: OrderSide,
    quantity: float,
    minute: int,
    kind: OrderType = "market",
) -> Execution:
    return Execution(
        execution_id=execution_id,
        order_id=execution_id,
        symbol=BTCUSDT,
        side=side,
        price=100.0,
        quantity=quantity,
        timestamp=WINDOW_START.replace(minute=minute),
        kind=kind,
    )


def _stop_loss_filling_while_positions_answer(exchange: Mock) -> None:
    positions_answered = asyncio.Event()

    async def get_open_positions(symbols: list[Symbol]) -> dict:
        await asyncio.sleep(0)
        positions_answered.set()
        return {}

    async def get_executions_since(*window: object) -> list[Execution]:
        if not positions_answered.is_set():
            return []
        return [_execution("stop", OrderSide.SELL, 1.0, minute=1, kind="stop-loss")]

    exchange.get_open_positions.side_effect = get_open_positions
    exchange.get_executions_since.side_effect = get_executions_since


def _long(quantity: float) -> PositionSnapshot:
    return PositionSnapshot(
        symbol=BTCUSDT,
        side=PositionSide.LONG,
        quantity=quantity,
        average_entry_price=100.0,
        entry_time=WINDOW_START,
        leverage=1.0,
        liquidation_price=1.0,
        stop_loss_price=None,
        take_profit_price=None,
    )


async def _take_snapshot(
    account: FuturesAccount,
    requirement: AccountRequirement,
    *,
    executions_since: datetime,
    report_fills: bool = False,
    base_delay: float = BASE_DELAY_SECONDS,
) -> AccountSnapshot:
    request = requirement.state_request(report_fills, MAX_ATTEMPTS, base_delay)
    return await account._snapshot(
        requirement, request, executions_since=executions_since
    )


@pytest.fixture
def exchange(make_venue: Callable[..., Mock]) -> Mock:
    exchange = make_venue()
    exchange.get_open_positions.return_value = {}
    return exchange


def test_set_margin_mode(exchange):
    account = FuturesAccount(exchange)

    action = account.set_margin_mode(BTCUSDT, MarginMode.CROSS)

    assert isinstance(action, SetMarginModeAction)
    assert action.exchange is exchange
    assert action.symbol == BTCUSDT
    assert action.margin_mode == MarginMode.CROSS


def test_set_leverage(exchange):
    account = FuturesAccount(exchange)

    action = account.set_leverage(BTCUSDT, 1.2)

    assert isinstance(action, SetLeverageAction)
    assert action.exchange is exchange
    assert action.symbol == BTCUSDT
    assert action.leverage == 1.2


@pytest.mark.parametrize("leverage", [0.5, float("nan")])
def test_set_leverage_below_one(exchange, leverage):
    account = FuturesAccount(exchange)

    with pytest.raises(ValueError, match="`leverage` must be at least 1"):
        account.set_leverage(BTCUSDT, leverage)


def test_cancel_order(exchange):
    account = FuturesAccount(exchange)

    action = account.cancel_order(BTCUSDT, "order-123")

    assert isinstance(action, CancelOrderByIdAction)
    assert action.exchange is exchange
    assert action.symbol == BTCUSDT
    assert action.order_id == "order-123"


def test_cancel_orders(exchange):
    account = FuturesAccount(exchange)

    action = account.cancel_orders(BTCUSDT)

    assert isinstance(action, CancelOrdersForSymbolAction)
    assert action.exchange is exchange
    assert action.symbol == BTCUSDT


def test_cancel_by_a_blank_tag(exchange):
    account = FuturesAccount(exchange)

    with pytest.raises(ValueError, match="Tag cannot be empty"):
        account.cancel_orders(BTCUSDT, tag=" ")


def test_move_stop_loss(exchange):
    account = FuturesAccount(exchange)

    action = account.move_stop_loss(BTCUSDT, 42_000.0)

    assert isinstance(action, UpdatePositionStopLossAction)
    assert action.exchange is exchange
    assert action.symbol == BTCUSDT
    assert action.trigger_price == 42_000.0


def test_move_take_profit(exchange):
    account = FuturesAccount(exchange)

    action = account.move_take_profit(BTCUSDT, 55_000.0)

    assert isinstance(action, UpdatePositionTakeProfitAction)
    assert action.exchange is exchange
    assert action.symbol == BTCUSDT
    assert action.trigger_price == 55_000.0


@pytest.mark.parametrize("price", [0.0, -1.0, float("nan")])
def test_move_stop_loss_with_a_price_not_above_zero(exchange, price):
    account = FuturesAccount(exchange)

    with pytest.raises(ValueError, match="`price` must be greater than 0"):
        account.move_stop_loss(BTCUSDT, price)


@pytest.mark.parametrize("price", [0.0, -1.0, float("nan")])
def test_move_take_profit_with_a_price_not_above_zero(exchange, price):
    account = FuturesAccount(exchange)

    with pytest.raises(ValueError, match="`price` must be greater than 0"):
        account.move_take_profit(BTCUSDT, price)


@pytest.fixture
async def account(
    make_futures_account: Callable[..., FuturesAccount],
) -> FuturesAccount:
    account = make_futures_account()
    await account._read_instruments([BTCUSDT])
    return account


class TestCloseTrackedPosition:
    def test_a_tracked_long_is_closed_with_a_sell_of_its_quantity(self, account):
        exit_order = _tracked_long_exit(account)

        assert exit_order.symbol == BTCUSDT
        assert exit_order.side == OrderSide.SELL
        assert exit_order.quantity == 3.0
        assert exit_order.reduce_only is False

    def test_a_tracked_short_is_closed_with_a_buy(self, account):
        exit_order = account.close_tracked_position(
            BTCUSDT, TrackedPosition(PositionSide.SHORT, 5.0)
        ).build()

        assert exit_order.side == OrderSide.BUY
        assert exit_order.quantity == 5.0
        assert exit_order.reduce_only is False

    def test_a_closing_ratio_closes_that_share_of_the_tracked_position(self, account):
        exit_order = account.close_tracked_position(
            BTCUSDT, TrackedPosition(PositionSide.LONG, 2.0), closing_ratio=0.25
        ).build()

        assert exit_order.quantity == 0.5

    async def test_a_decimal_closing_ratio_closes_its_exact_share(
        self, make_futures_account
    ):
        account = make_futures_account(quantity_step=0.01)
        await account._read_instruments([BTCUSDT])

        exit_order = account.close_tracked_position(
            BTCUSDT, TrackedPosition(PositionSide.LONG, 0.1), closing_ratio=0.7
        ).build()

        assert exit_order.quantity == 0.07

    async def test_a_share_under_one_step_is_built_carrying_its_denial(
        self, make_futures_account
    ):
        account = make_futures_account(quantity_step=0.01)
        await account._read_instruments([BTCUSDT])

        exit_order = account.close_tracked_position(
            BTCUSDT, TrackedPosition(PositionSide.LONG, 0.1), closing_ratio=0.05
        ).build()

        assert "under one quantity step" in exit_order.denial

    def test_a_symbol_the_account_never_declared_is_refused_when_built(
        self, make_futures_account
    ):
        builder = make_futures_account().close_tracked_position(
            BTCUSDT, TrackedPosition(PositionSide.LONG, 0.1), closing_ratio=0.7
        )

        with pytest.raises(BotCriticalError, match="without declaring it"):
            builder.build()


class TestExitMarker:
    def test_a_long_exit_is_marked_an_exit(self, account):
        assert account.long_exit(BTCUSDT, 1.0).build().is_exit is True

    def test_a_short_exit_is_marked_an_exit(self, account):
        assert account.short_exit(BTCUSDT, 1.0).build().is_exit is True

    def test_an_exit_that_is_not_reduce_only_is_marked_an_exit(self, account):
        exit_order = account.long_exit(BTCUSDT, 1.0, reduce_only=False).build()

        assert exit_order.is_exit is True

    def test_a_limit_exit_is_marked_an_exit(self, account):
        assert account.long_exit(BTCUSDT, 1.0).limit(110.0).build().is_exit is True

    def test_the_exit_of_a_tracked_position_is_marked_an_exit(self, account):
        assert _tracked_long_exit(account).is_exit is True

    def test_the_close_of_a_symbol_is_marked_an_exit(self, account):
        assert account.close_position(BTCUSDT).build().is_exit is True

    @pytest.mark.parametrize(("reduce_only", "is_exit"), [(True, True), (False, False)])
    def test_the_replacement_of_a_resting_order_is_an_exit_when_it_reduces_only(
        self, account, create_resting_order, reduce_only, is_exit
    ):
        resting = create_resting_order(reduce_only=reduce_only)

        modify_action = account.update_order(resting, limit_price=104.0)

        assert modify_action.modifications[0].order.is_exit is is_exit

    def test_the_close_of_a_removed_position_is_not_an_exit(self, account):
        assert account._close_removed_position(BTCUSDT).is_exit is False

    def test_a_long_entry_is_not_marked_an_exit(self, account):
        assert account.long_entry(BTCUSDT, 1.0).build().is_exit is False

    def test_a_short_entry_is_not_marked_an_exit(self, account):
        assert account.short_entry(BTCUSDT, 1.0).build().is_exit is False


def test_close_position_with_a_ratio_outside_a_share(exchange):
    account = FuturesAccount(exchange)

    with pytest.raises(ValueError, match="`closing_ratio` must be within"):
        account.close_position(BTCUSDT, closing_ratio=1.5)


def test_close_tracked_position_with_a_ratio_outside_a_share(exchange):
    account = FuturesAccount(exchange)

    with pytest.raises(ValueError, match="`closing_ratio` must be within"):
        account.close_tracked_position(
            BTCUSDT, TrackedPosition(PositionSide.LONG, 2.0), 1.5
        )


class TestSnapshot:
    async def test_fetches_only_the_declared_fields(self, exchange):
        exchange.get_open_positions.return_value = {}
        account = FuturesAccount(exchange)

        await _take_snapshot(
            account,
            AccountRequirement(account=account, positions=True),
            executions_since=WINDOW_START,
        )

        exchange.get_open_positions.assert_awaited_once()
        exchange.get_open_orders.assert_not_awaited()
        exchange.get_balances.assert_not_awaited()
        exchange.get_margin_settings.assert_not_awaited()
        exchange.get_executions_since.assert_not_awaited()
        exchange.get_equity.assert_not_awaited()

    async def test_declared_symbols_scope_every_account_wide_read(self, exchange):
        exchange.get_open_positions.return_value = {}
        exchange.get_open_orders.return_value = []
        exchange.get_balances.return_value = {}
        exchange.get_executions_since.return_value = []
        account = FuturesAccount(exchange)

        await _take_snapshot(
            account,
            AccountRequirement(
                account=account,
                symbols=(BTCUSDT,),
                positions=True,
                open_orders=True,
                balances=True,
                executions=True,
            ),
            executions_since=WINDOW_START,
        )

        exchange.get_open_positions.assert_awaited_once_with((BTCUSDT,))
        exchange.get_open_orders.assert_awaited_once_with((BTCUSDT,))
        exchange.get_balances.assert_awaited_once_with((BTCUSDT,))
        exchange.get_executions_since.assert_awaited_once_with(WINDOW_START, (BTCUSDT,))

    async def test_an_undeclared_equity_is_refused_after_the_read(self, exchange):
        exchange.get_balances.return_value = {}
        account = FuturesAccount(exchange)
        snapshot = await _take_snapshot(
            account,
            AccountRequirement(account=account, balances=True),
            executions_since=WINDOW_START,
        )

        with pytest.raises(BotCriticalError, match="did not declare"):
            snapshot.equity("USDT")

    async def test_populates_the_declared_fields(self, exchange):
        balance = Balance.compute(available=800.0, locked=200.0)
        exchange.get_balances.return_value = {"USDT": balance}
        exchange.get_open_orders.return_value = []
        account = FuturesAccount(exchange)

        snapshot = await _take_snapshot(
            account,
            AccountRequirement(account=account, balances=True, open_orders=True),
            executions_since=WINDOW_START,
        )

        assert snapshot.balance("USDT") == balance
        assert snapshot.open_orders(BTCUSDT) == []

    async def test_snapshot_carries_the_account_name(self, exchange):
        account = FuturesAccount(exchange, name="hedge")

        snapshot = await _take_snapshot(
            account,
            AccountRequirement(account=account),
            executions_since=WINDOW_START,
        )

        with pytest.raises(BotCriticalError, match="hedge"):
            snapshot.position(BTCUSDT)

    async def test_nothing_declared_fetches_nothing(self, exchange):
        account = FuturesAccount(exchange)

        await _take_snapshot(
            account,
            AccountRequirement(account=account),
            executions_since=WINDOW_START,
        )

        exchange.get_open_positions.assert_not_awaited()
        exchange.get_open_orders.assert_not_awaited()
        exchange.get_balances.assert_not_awaited()

    async def test_fills_window_forwarded_to_the_exchange(self, exchange):
        since = datetime(2026, 5, 1)
        exchange.get_executions_since.return_value = []
        account = FuturesAccount(exchange)

        await _take_snapshot(
            account,
            AccountRequirement(account=account, executions=True),
            executions_since=since,
        )

        exchange.get_executions_since.assert_awaited_once_with(since, ())

    async def test_report_fills_reads_executions_even_when_undeclared(self, exchange):
        exchange.get_executions_since.return_value = []
        account = FuturesAccount(exchange)

        await _take_snapshot(
            account,
            AccountRequirement(account=account, symbols=(BTCUSDT,)),
            executions_since=WINDOW_START,
            report_fills=True,
        )

        exchange.get_executions_since.assert_awaited_once_with(WINDOW_START, (BTCUSDT,))

    async def test_report_fills_alone_does_not_read_an_account_with_no_symbols(
        self, exchange
    ):
        account = FuturesAccount(exchange)

        await _take_snapshot(
            account,
            AccountRequirement(account=account),
            executions_since=WINDOW_START,
            report_fills=True,
        )

        exchange.get_executions_since.assert_not_awaited()

    async def test_report_fills_alone_still_raises_on_the_strategy_accessor(
        self, exchange
    ):
        stop_loss = Execution(
            execution_id="sl-1",
            order_id="sl-1",
            symbol=BTCUSDT,
            side=OrderSide.SELL,
            price=90.0,
            quantity=1.0,
            timestamp=WINDOW_START,
            kind="stop-loss",
        )
        exchange.get_executions_since.return_value = [stop_loss]
        account = FuturesAccount(exchange)

        snapshot = await _take_snapshot(
            account,
            AccountRequirement(account=account, symbols=(BTCUSDT,)),
            executions_since=WINDOW_START,
            report_fills=True,
        )

        with pytest.raises(BotCriticalError, match="executions=True"):
            snapshot.stop_loss_fills(BTCUSDT)

    async def test_positions_read_alongside_executions_undeclared(self, exchange):
        exchange.get_executions_since.return_value = []
        account = FuturesAccount(exchange)

        await _take_snapshot(
            account,
            AccountRequirement(account=account, symbols=(BTCUSDT,)),
            executions_since=WINDOW_START,
            report_fills=True,
        )

        exchange.get_open_positions.assert_awaited_once_with((BTCUSDT,))

    async def test_positions_read_for_attribution_stay_undeclared(self, exchange):
        exchange.get_executions_since.return_value = []
        account = FuturesAccount(exchange)

        snapshot = await _take_snapshot(
            account,
            AccountRequirement(account=account, symbols=(BTCUSDT,)),
            executions_since=WINDOW_START,
            report_fills=True,
        )

        with pytest.raises(BotCriticalError, match="positions=True"):
            snapshot.position(BTCUSDT)

    async def test_executions_carry_what_they_did_to_the_position(self, exchange):
        exchange.get_executions_since.return_value = [
            _execution("entry", OrderSide.BUY, 2.0, minute=1),
            _execution("exit", OrderSide.SELL, 1.0, minute=2),
        ]
        exchange.get_open_positions.return_value = {BTCUSDT: _long(1.0)}
        account = FuturesAccount(exchange)

        snapshot = await _take_snapshot(
            account,
            AccountRequirement(account=account, symbols=(BTCUSDT,), executions=True),
            executions_since=WINDOW_START,
        )

        assert snapshot._effects_by_execution_id() == {
            "entry": "open",
            "exit": "reduce",
        }

    async def test_executions_hold_a_stop_loss_filled_while_positions_answer(
        self, exchange
    ):
        _stop_loss_filling_while_positions_answer(exchange)
        account = FuturesAccount(exchange)

        snapshot = await _take_snapshot(
            account,
            AccountRequirement(account=account, symbols=(BTCUSDT,), executions=True),
            executions_since=WINDOW_START,
        )

        assert [e.execution_id for e in snapshot.stop_loss_fills(BTCUSDT)] == ["stop"]

    async def test_entry_fills_are_not_part_of_the_snapshot(self, exchange):
        account = FuturesAccount(exchange)

        await _take_snapshot(
            account,
            AccountRequirement(account=account, notify_entry_fills=True),
            executions_since=WINDOW_START,
        )

        exchange.get_executions_since.assert_not_awaited()

    async def test_executions_queried_on_demand(self, exchange):
        since = datetime(2026, 5, 1)
        exchange.get_executions_since.return_value = []
        account = FuturesAccount(exchange)

        fills = await account._executions_since(since, [BTCUSDT])

        exchange.get_executions_since.assert_awaited_once_with(since, [BTCUSDT])
        assert fills == []

    async def test_every_kind_the_venue_booked_is_returned(self, exchange):
        stop_loss = _execution("stop-1", OrderSide.SELL, 1.0, 1, kind="stop-loss")
        entry = _execution("entry-1", OrderSide.BUY, 1.0, 2, kind="limit")
        exchange.get_executions_since.return_value = [stop_loss, entry]
        account = FuturesAccount(exchange)

        fills = await account._executions_since(datetime(2026, 5, 1), [BTCUSDT])

        assert fills == [stop_loss, entry]

    async def test_equity_fetched_per_declared_currency(self, exchange):
        exchange.get_equity.side_effect = [10_000.0, 9_000.0]
        account = FuturesAccount(exchange)

        snapshot = await _take_snapshot(
            account,
            AccountRequirement(account=account, equity=("USDT", "USDC")),
            executions_since=WINDOW_START,
        )

        assert snapshot.equity("USDT") == 10_000.0
        assert snapshot.equity("USDC") == 9_000.0

    async def test_recoverable_errors_propagate(self, exchange):
        exchange.get_executions_since.side_effect = ExchangeRecoverableError(
            "rejected read"
        )
        account = FuturesAccount(exchange)

        with pytest.raises(ExchangeRecoverableError, match="rejected read"):
            await _take_snapshot(
                account,
                AccountRequirement(account=account, executions=True),
                executions_since=datetime(2026, 5, 1),
            )

    async def test_reads_retry_on_transient_errors(self, exchange):
        exchange.get_open_positions.side_effect = [
            ExchangeTransientError("502"),
            {},
        ]
        account = FuturesAccount(exchange)

        snapshot = await _take_snapshot(
            account,
            AccountRequirement(account=account, positions=True),
            executions_since=WINDOW_START,
            base_delay=0.0,
        )

        assert snapshot.position(BTCUSDT) is None
        assert exchange.get_open_positions.await_count == 2

    async def test_positions_on_a_symbol_quoted_outside_its_margin_without_balances(
        self, exchange
    ):
        account = FuturesAccount(exchange)

        snapshot = await _take_snapshot(
            account,
            AccountRequirement(
                account=account, symbols=(BTCUSD_SETTLED_IN_USDT,), positions=True
            ),
            executions_since=WINDOW_START,
        )

        assert snapshot.position(BTCUSD_SETTLED_IN_USDT) is None
        exchange.get_quote_conversion_rate.assert_not_awaited()


class TestAttributedExecutions:
    async def test_executions_carry_what_they_did_to_the_position(self, exchange):
        exchange.get_executions_since.return_value = [
            _execution("entry", OrderSide.BUY, 2.0, minute=1),
            _execution("exit", OrderSide.SELL, 1.0, minute=2),
        ]
        exchange.get_open_positions.return_value = {BTCUSDT: _long(1.0)}
        account = FuturesAccount(exchange)

        executions = await account._attributed_executions(WINDOW_START, [BTCUSDT])

        assert [execution.effect for execution in executions] == ["open", "reduce"]

    async def test_executions_hold_a_stop_loss_filled_while_positions_answer(
        self, exchange
    ):
        _stop_loss_filling_while_positions_answer(exchange)
        account = FuturesAccount(exchange)

        executions = await account._attributed_executions(WINDOW_START, [BTCUSDT])

        assert [e.execution_id for e in executions] == ["stop"]

    async def test_both_reads_are_scoped_to_the_symbols_and_the_window(self, exchange):
        exchange.get_executions_since.return_value = []
        account = FuturesAccount(exchange)

        await account._attributed_executions(WINDOW_START, iter([BTCUSDT]))

        exchange.get_open_positions.assert_awaited_once_with([BTCUSDT])
        exchange.get_executions_since.assert_awaited_once_with(WINDOW_START, [BTCUSDT])

    async def test_reads_retry_on_transient_errors(self, exchange):
        exchange.get_open_positions.side_effect = [ExchangeTransientError("502"), {}]
        exchange.get_executions_since.return_value = []
        account = FuturesAccount(exchange)

        await account._attributed_executions(WINDOW_START, [BTCUSDT], base_delay=0.0)

        assert exchange.get_open_positions.await_count == 2

    async def test_a_recoverable_read_failure_is_not_retried(self, exchange):
        exchange.get_executions_since.side_effect = ExchangeRecoverableError(
            "rejected read"
        )
        account = FuturesAccount(exchange)

        with pytest.raises(ExchangeRecoverableError, match="rejected read"):
            await account._attributed_executions(WINDOW_START, [BTCUSDT])

        exchange.get_executions_since.assert_awaited_once()


class TestUnlistedAmong:
    async def test_names_the_symbols_the_venue_lists_no_contract_for(self, exchange):
        exchange.get_instrument.side_effect = _list_only(ETHUSDT)
        account = FuturesAccount(exchange)

        unlisted = await account._unlisted_among([BTCUSDT, ETHUSDT])

        assert unlisted == frozenset({BTCUSDT})


def _tracked_long_exit(futures_account: FuturesAccount) -> BatchableOrderAction:
    return futures_account.close_tracked_position(
        BTCUSDT, TrackedPosition(PositionSide.LONG, 3.0)
    ).build()


def _list_only(listed: Symbol):
    async def get_instrument(symbol: Symbol) -> None:
        if symbol != listed:
            raise SymbolNotListedError(f"{symbol} is not listed")

    return get_instrument
