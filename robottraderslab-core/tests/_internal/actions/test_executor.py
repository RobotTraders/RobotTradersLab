import asyncio
import logging
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock, patch

import pytest

from robottraderslab_core import Symbol
from robottraderslab_core._internal import (
    ActionResult,
    BaseExchangeAction,
    BookKeeper,
    execute_setting,
    execute_trading_actions,
)
from robottraderslab_core.engine import EXECUTOR_LOGGER_NAME
from robottraderslab_core.exceptions import (
    ExchangeCriticalError,
    ExchangeRecoverableError,
    ExchangeTransientError,
    InsufficientMarginError,
)
from robottraderslab_core.exchanges import (
    FuturesExchangeProtocol,
    OrderFill,
    OrderPlacement,
    OrderSide,
    OrderType,
    PlacedOrder,
    VenueFill,
)
from robottraderslab_core.futures.futures_limit_order import FuturesLimitOrderAction
from robottraderslab_core.futures.futures_market_order import FuturesMarketOrderAction
from robottraderslab_core.futures.futures_order_batch import (
    FuturesOrderBatchAction,
    FuturesOrderModifyAction,
    OrderReplacement,
)


def stamped(fill: VenueFill, kind: OrderType, client_order_id: str) -> OrderFill:
    return OrderFill(
        order_id=fill.order_id,
        symbol=fill.symbol,
        side=fill.side,
        quantity=fill.quantity,
        kind=kind,
        timestamp=fill.timestamp,
        filled_value=fill.filled_value,
        client_order_id=client_order_id,
        source="strategy",
    )


async def test_executes_all_actions():
    get_fill = AsyncMock(
        return_value=VenueFill(
            order_id="test",
            symbol=Symbol.create("BTC/USDT"),
            side=OrderSide.BUY,
            quantity=1.0,
        )
    )
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    mock_exchange.place_market_order = AsyncMock(
        return_value=PlacedOrder(order_id="test", get_fill=get_fill)
    )
    mock_exchange.place_limit_order = AsyncMock(
        return_value=PlacedOrder(order_id="test")
    )

    sample_actions: list[BaseExchangeAction] = [
        FuturesMarketOrderAction(
            exchange=mock_exchange,
            symbol="BTC/USDT",
            side=OrderSide.BUY,
            quantity=1.0,
        ),
        FuturesLimitOrderAction(
            exchange=mock_exchange,
            symbol="ETH/USDT",
            side=OrderSide.SELL,
            quantity=2.0,
            price=2000.0,
        ),
    ]

    await execute_trading_actions(sample_actions)

    mock_exchange.place_market_order.assert_called_once()
    mock_exchange.place_limit_order.assert_called_once()


async def test_executes_all_actions_even_if_one_action_fails():
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    mock_exchange.place_market_order = AsyncMock(side_effect=ValueError("Test error"))
    mock_exchange.place_limit_order = AsyncMock(
        return_value=PlacedOrder(order_id="test")
    )

    sample_actions: list[BaseExchangeAction] = [
        FuturesMarketOrderAction(
            exchange=mock_exchange,
            symbol="BTC/USDT",
            side=OrderSide.BUY,
            quantity=1.0,
        ),
        FuturesLimitOrderAction(
            exchange=mock_exchange,
            symbol="ETH/USDT",
            side=OrderSide.SELL,
            quantity=2.0,
            price=2000.0,
        ),
    ]

    await execute_trading_actions(sample_actions)

    mock_exchange.place_market_order.assert_called_once()
    mock_exchange.place_limit_order.assert_called_once()


async def test_with_empty_list():
    await execute_trading_actions([])


async def test_internal_error_log_names_action_and_symbol(caplog):
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    mock_exchange.place_market_order = AsyncMock(side_effect=ValueError("boom"))
    action = FuturesMarketOrderAction(
        exchange=mock_exchange,
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        quantity=1.0,
    )

    with caplog.at_level(logging.ERROR):
        await execute_trading_actions([action])

    assert "Internal error in FuturesMarketOrderAction (BTC/USDT): boom" in caplog.text


async def test_the_executor_logs_under_the_name_the_engine_gate_lists(caplog):
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    mock_exchange.place_market_order = AsyncMock(side_effect=ValueError("boom"))
    action = FuturesMarketOrderAction(
        exchange=mock_exchange,
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        quantity=1.0,
    )

    with caplog.at_level(logging.ERROR):
        await execute_trading_actions([action])

    assert [record.name for record in caplog.records] == [EXECUTOR_LOGGER_NAME]


async def test_rejection_log_names_action_and_symbol(caplog):
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    mock_exchange.place_market_order = AsyncMock(
        side_effect=ExchangeRecoverableError("Insufficient balance")
    )
    action = FuturesMarketOrderAction(
        exchange=mock_exchange,
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        quantity=1.0,
    )

    with caplog.at_level(logging.WARNING):
        await execute_trading_actions([action])

    rejection = next(
        record for record in caplog.records if "Exchange rejected" in record.message
    )
    assert rejection.levelno == logging.WARNING
    assert rejection.getMessage() == (
        "Exchange rejected FuturesMarketOrderAction (BTC/USDT): Insufficient balance"
    )


def exchange_answering(*answers: object) -> Mock:
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    mock_exchange.place_market_order = AsyncMock(
        spec=FuturesExchangeProtocol.place_market_order, side_effect=list(answers)
    )
    return mock_exchange


def an_exit(mock_exchange: Mock) -> FuturesMarketOrderAction:
    return FuturesMarketOrderAction(
        exchange=mock_exchange,
        symbol="ETH/USDT:USDT",
        side=OrderSide.SELL,
        quantity=0.04,
        tag="4h",
        is_exit=True,
    )


def an_entry(
    mock_exchange: Mock, symbol: str, tag: str | None = None
) -> FuturesMarketOrderAction:
    return FuturesMarketOrderAction(
        exchange=mock_exchange,
        symbol=symbol,
        side=OrderSide.BUY,
        quantity=1.0,
        tag=tag,
    )


def two_entries_refused_for_margin() -> list[FuturesMarketOrderAction]:
    mock_exchange = exchange_answering(
        InsufficientMarginError("25202"), InsufficientMarginError("25202")
    )
    return [an_entry(mock_exchange, "ETH/USDT:USDT") for _ in range(2)]


async def run_an_exit(mock_exchange: Mock, **options: Any) -> None:
    await execute_trading_actions([an_exit(mock_exchange)], **options)


async def test_a_refused_exit_is_an_error_naming_symbol_profile_and_answer(caplog):
    mock_exchange = exchange_answering(
        ExchangeRecoverableError("25202 Insufficient balance")
    )

    with caplog.at_level(logging.INFO):
        await run_an_exit(mock_exchange)

    (record,) = caplog.records
    assert record.levelno == logging.ERROR
    assert "profile ETH/USDT:USDT@4h" in record.getMessage()
    assert "25202 Insufficient balance" in record.getMessage()


async def test_a_refused_reduce_only_order_is_an_error(caplog):
    mock_exchange = exchange_answering(
        ExchangeRecoverableError("25202 Insufficient balance")
    )
    reduce_only_order = FuturesMarketOrderAction(
        exchange=mock_exchange,
        symbol="ETH/USDT:USDT",
        side=OrderSide.SELL,
        quantity=1.0,
        reduce_only=True,
    )

    with caplog.at_level(logging.INFO):
        await execute_trading_actions([reduce_only_order])

    (record,) = caplog.records
    assert record.levelno == logging.ERROR


async def test_an_exit_that_outlasts_its_attempts_names_its_profile(caplog):
    mock_exchange = exchange_answering(ExchangeTransientError("timeout"))

    with caplog.at_level(logging.ERROR):
        await run_an_exit(mock_exchange, max_attempts=1, base_delay=0)

    assert "(ETH/USDT:USDT, profile ETH/USDT:USDT@4h) skipped" in caplog.text


def a_reduce_only_limit_order(error: Exception) -> FuturesLimitOrderAction:
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    mock_exchange.place_limit_order = AsyncMock(
        spec=FuturesExchangeProtocol.place_limit_order, side_effect=error
    )
    return FuturesLimitOrderAction(
        exchange=mock_exchange,
        symbol="ETH/USDT:USDT",
        side=OrderSide.SELL,
        quantity=1.0,
        price=2000.0,
        reduce_only=True,
    )


async def test_a_refused_reduce_only_limit_order_is_an_error(caplog):
    reduce_only_order = a_reduce_only_limit_order(
        ExchangeRecoverableError("25202 Insufficient balance")
    )

    with caplog.at_level(logging.INFO):
        await execute_trading_actions([reduce_only_order])

    (record,) = caplog.records
    assert record.levelno == logging.ERROR


async def test_a_reduce_only_order_that_outlasts_its_attempts_names_its_profile(caplog):
    mock_exchange = exchange_answering(ExchangeTransientError("timeout"))
    reduce_only_order = FuturesMarketOrderAction(
        exchange=mock_exchange,
        symbol="ETH/USDT:USDT",
        side=OrderSide.SELL,
        quantity=0.04,
        tag="4h",
        reduce_only=True,
    )

    with caplog.at_level(logging.ERROR):
        await execute_trading_actions([reduce_only_order], max_attempts=1, base_delay=0)

    assert "(ETH/USDT:USDT, profile ETH/USDT:USDT@4h) skipped" in caplog.text


async def test_an_exit_with_an_internal_error_names_its_profile(caplog):
    mock_exchange = exchange_answering(ValueError("boom"))

    with caplog.at_level(logging.ERROR):
        await run_an_exit(mock_exchange)

    assert (
        "Internal error in FuturesMarketOrderAction "
        "(ETH/USDT:USDT, profile ETH/USDT:USDT@4h): boom"
    ) in caplog.text


async def test_entries_refused_for_margin_are_one_warning_and_the_others_go_through(
    caplog,
):
    mock_exchange = exchange_answering(
        InsufficientMarginError("25202 Insufficient balance"),
        PlacedOrder(order_id="accepted"),
        InsufficientMarginError("25202 Insufficient balance"),
    )
    entries = [
        an_entry(mock_exchange, symbol, "4h-fast")
        for symbol in ("ETH/USDT:USDT", "BTC/USDT:USDT", "HYPE/USDT:USDT")
    ]

    with caplog.at_level(logging.INFO):
        post_execution_callbacks = await execute_trading_actions(
            entries, report_margin_refusals_together=True
        )

    assert len(post_execution_callbacks) == 1
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert "2 not placed (ETH/USDT:USDT@4h-fast, HYPE/USDT:USDT@4h-fast)" in (
        record.getMessage()
    )


async def test_entries_refused_for_margin_are_one_line_each_unless_asked_to_join(
    caplog,
):
    entries = two_entries_refused_for_margin()

    with caplog.at_level(logging.INFO):
        await execute_trading_actions(entries)

    assert [record.levelno for record in caplog.records] == [
        logging.WARNING,
        logging.WARNING,
    ]
    assert "fully committed" not in caplog.text


async def test_entries_refused_for_margin_are_one_warning_when_actions_wait_on_others(
    caplog,
):
    first, second = two_entries_refused_for_margin()

    with caplog.at_level(logging.INFO):
        await execute_trading_actions(
            [first, second],
            declared_waits={first.id: (), second.id: (first.id,)},
            report_margin_refusals_together=True,
        )

    assert len(caplog.records) == 1
    assert "2 not placed" in caplog.text


async def test_continues_execution_on_exchange_warning_error():
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    mock_exchange.place_market_order = AsyncMock(
        side_effect=ExchangeRecoverableError("Insufficient balance")
    )
    mock_exchange.place_limit_order = AsyncMock(
        return_value=PlacedOrder(order_id="test")
    )

    sample_actions: list[BaseExchangeAction] = [
        FuturesMarketOrderAction(
            exchange=mock_exchange,
            symbol="BTC/USDT",
            side=OrderSide.BUY,
            quantity=1.0,
        ),
        FuturesLimitOrderAction(
            exchange=mock_exchange,
            symbol="ETH/USDT",
            side=OrderSide.SELL,
            quantity=2.0,
            price=2000.0,
        ),
    ]

    await execute_trading_actions(sample_actions)

    mock_exchange.place_market_order.assert_called_once()
    mock_exchange.place_limit_order.assert_called_once()


async def test_with_critical_error_during_execution():
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    mock_exchange.place_market_order = AsyncMock(
        side_effect=ExchangeCriticalError("Critical failure")
    )

    sample_actions: list[BaseExchangeAction] = [
        FuturesMarketOrderAction(
            exchange=mock_exchange,
            symbol="BTC/USDT",
            side=OrderSide.BUY,
            quantity=1.0,
        ),
    ]

    with pytest.raises(ExchangeCriticalError, match="Critical failure"):
        await execute_trading_actions(sample_actions)


async def test_execution_callbacks_with_executed_market_order():
    plugin_fill = VenueFill(
        order_id="test",
        symbol=Symbol.create("BTC/USDT"),
        side=OrderSide.BUY,
        quantity=1.0,
    )
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    mock_exchange.place_market_order = AsyncMock(
        return_value=PlacedOrder(
            order_id="test",
            get_fill=AsyncMock(return_value=plugin_fill),
        )
    )
    action = FuturesMarketOrderAction(
        exchange=mock_exchange,
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        quantity=1.0,
    )
    execution_callback = AsyncMock()

    post_execution_callbacks = await execute_trading_actions(
        [action],
        on_order_filled=[execution_callback],
    )
    for post_callback in post_execution_callbacks:
        await post_callback()

    execution_callback.assert_awaited_once_with(
        stamped(plugin_fill, "market", action.client_order_id)
    )


async def test_execution_callbacks_with_executed_limit_order():
    plugin_fill = VenueFill(
        order_id="test",
        symbol=Symbol.create("BTC/USDT"),
        side=OrderSide.BUY,
        quantity=1.0,
    )
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    mock_exchange.place_limit_order = AsyncMock(
        return_value=PlacedOrder(
            order_id="test",
            get_fill=AsyncMock(return_value=plugin_fill),
        )
    )
    action = FuturesLimitOrderAction(
        exchange=mock_exchange,
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        quantity=1.0,
        price=50000.0,
    )
    execution_callback = AsyncMock()

    post_execution_callbacks = await execute_trading_actions(
        [action],
        on_order_filled=[execution_callback],
    )
    for post_callback in post_execution_callbacks:
        await post_callback()

    execution_callback.assert_awaited_once_with(
        stamped(plugin_fill, "limit", action.client_order_id)
    )


async def test_execution_callbacks_with_none_executed_order():
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    mock_exchange.place_limit_order = AsyncMock(
        return_value=PlacedOrder(
            order_id="test",
            get_fill=AsyncMock(return_value=None),
        )
    )
    action = FuturesLimitOrderAction(
        exchange=mock_exchange,
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        quantity=1.0,
        price=50000.0,
    )
    execution_callback = AsyncMock()

    post_execution_callbacks = await execute_trading_actions(
        [action],
        on_order_filled=[execution_callback],
    )
    for post_callback in post_execution_callbacks:
        await post_callback()

    execution_callback.assert_not_awaited()


async def test_execution_callback_with_failing_callback():
    plugin_fill = VenueFill(
        order_id="test",
        symbol=Symbol.create("BTC/USDT"),
        side=OrderSide.BUY,
        quantity=1.0,
    )
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    mock_exchange.place_market_order = AsyncMock(
        return_value=PlacedOrder(
            order_id="test",
            get_fill=AsyncMock(return_value=plugin_fill),
        )
    )
    action = FuturesMarketOrderAction(
        exchange=mock_exchange,
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        quantity=1.0,
    )
    failing_callback = AsyncMock(side_effect=RuntimeError("boom"))
    passing_callback = AsyncMock()

    post_execution_callbacks = await execute_trading_actions(
        [action],
        on_order_filled=[failing_callback, passing_callback],
    )
    for post_callback in post_execution_callbacks:
        await post_callback()

    stamped_fill = stamped(plugin_fill, "market", action.client_order_id)
    failing_callback.assert_awaited_once_with(stamped_fill)
    passing_callback.assert_awaited_once_with(stamped_fill)


@patch("robottraderslab_core._internal.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_transient_error_with_recovery(mock_sleep):
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    mock_exchange.place_market_order = AsyncMock(
        side_effect=[
            ExchangeTransientError("502"),
            PlacedOrder(order_id="test"),
        ]
    )
    action = FuturesMarketOrderAction(
        exchange=mock_exchange,
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        quantity=1.0,
    )

    await execute_trading_actions([action])

    assert mock_exchange.place_market_order.call_count == 2


@patch("robottraderslab_core._internal.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_transient_error_exhausted(mock_sleep, caplog):
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    mock_exchange.place_market_order = AsyncMock(
        side_effect=ExchangeTransientError("502")
    )
    mock_exchange.place_limit_order = AsyncMock(
        return_value=PlacedOrder(order_id="test")
    )

    actions: list[BaseExchangeAction] = [
        FuturesMarketOrderAction(
            exchange=mock_exchange,
            symbol="BTC/USDT",
            side=OrderSide.BUY,
            quantity=1.0,
        ),
        FuturesLimitOrderAction(
            exchange=mock_exchange,
            symbol="ETH/USDT",
            side=OrderSide.SELL,
            quantity=2.0,
            price=2000.0,
        ),
    ]

    with caplog.at_level(logging.WARNING):
        await execute_trading_actions(actions, max_attempts=2)

    assert mock_exchange.place_market_order.call_count == 2
    mock_exchange.place_limit_order.assert_called_once()
    skip = next(
        record for record in caplog.records if "skipped after" in record.message
    )
    assert skip.levelno == logging.WARNING
    assert skip.getMessage() == (
        "FuturesMarketOrderAction (BTC/USDT) skipped after 2 attempts: 502"
    )


@pytest.mark.parametrize(
    "action_of",
    [
        lambda exchange: FuturesMarketOrderAction(
            exchange=exchange,
            symbol="BTC/USDT",
            side=OrderSide.SELL,
            quantity=1.0,
            is_exit=True,
        ),
        lambda exchange: FuturesMarketOrderAction(
            exchange=exchange,
            symbol="BTC/USDT",
            side=OrderSide.SELL,
            quantity=1.0,
            reduce_only=True,
        ),
        lambda exchange: RecordedAction(
            symbol="BTC/USDT",
            label="one the executor cannot tell as an entry",
            log=[],
            error=ExchangeTransientError("502"),
        ),
    ],
    ids=["an exit", "a reduce-only order", "an action not known as an entry"],
)
async def test_a_transient_error_exhausted_by_what_closes_or_protects_is_an_error(
    action_of, caplog
):
    mock_exchange = AsyncMock(spec=FuturesExchangeProtocol)
    mock_exchange.place_market_order.side_effect = ExchangeTransientError("502")

    with caplog.at_level(logging.WARNING):
        await execute_trading_actions(
            [action_of(mock_exchange)], max_attempts=2, base_delay=0.0
        )

    skip = next(
        record for record in caplog.records if "skipped after" in record.message
    )
    assert skip.levelno == logging.ERROR


@pytest.mark.parametrize(
    ("action_of", "level"),
    [
        pytest.param(
            lambda exchange: FuturesLimitOrderAction(
                exchange=exchange,
                symbol="BTC/USDT",
                side=OrderSide.BUY,
                quantity=1.0,
                price=100.0,
            ),
            logging.WARNING,
            id="a limit entry",
        ),
        pytest.param(
            lambda exchange: FuturesLimitOrderAction(
                exchange=exchange,
                symbol="BTC/USDT",
                side=OrderSide.SELL,
                quantity=1.0,
                price=100.0,
                is_exit=True,
            ),
            logging.ERROR,
            id="a limit exit",
        ),
        pytest.param(
            lambda exchange: FuturesLimitOrderAction(
                exchange=exchange,
                symbol="BTC/USDT",
                side=OrderSide.SELL,
                quantity=1.0,
                price=100.0,
                reduce_only=True,
            ),
            logging.ERROR,
            id="a reduce-only limit order",
        ),
        pytest.param(
            lambda exchange: FuturesOrderBatchAction(
                exchange=exchange,
                symbol="BTC/USDT",
                orders=[
                    FuturesLimitOrderAction(
                        exchange=exchange,
                        symbol="BTC/USDT",
                        side=OrderSide.BUY,
                        quantity=1.0,
                        price=100.0,
                    )
                ],
            ),
            logging.WARNING,
            id="a batch of entries",
        ),
        pytest.param(
            lambda exchange: FuturesOrderBatchAction(
                exchange=exchange,
                symbol="BTC/USDT",
                orders=[
                    FuturesLimitOrderAction(
                        exchange=exchange,
                        symbol="BTC/USDT",
                        side=OrderSide.BUY,
                        quantity=1.0,
                        price=100.0,
                    ),
                    FuturesMarketOrderAction(
                        exchange=exchange,
                        symbol="BTC/USDT",
                        side=OrderSide.SELL,
                        quantity=1.0,
                        is_exit=True,
                    ),
                ],
            ),
            logging.ERROR,
            id="a batch holding an exit",
        ),
        pytest.param(
            lambda exchange: FuturesOrderModifyAction(
                exchange=exchange,
                symbol="BTC/USDT",
                modifications=[
                    OrderReplacement(
                        order_id="resting-1",
                        order=FuturesLimitOrderAction(
                            exchange=exchange,
                            symbol="BTC/USDT",
                            side=OrderSide.BUY,
                            quantity=1.0,
                            price=100.0,
                        ),
                    )
                ],
            ),
            logging.WARNING,
            id="a modification of entries",
        ),
        pytest.param(
            lambda exchange: FuturesOrderModifyAction(
                exchange=exchange,
                symbol="BTC/USDT",
                modifications=[
                    OrderReplacement(
                        order_id="resting-1",
                        order=FuturesLimitOrderAction(
                            exchange=exchange,
                            symbol="BTC/USDT",
                            side=OrderSide.BUY,
                            quantity=1.0,
                            price=100.0,
                        ),
                    ),
                    OrderReplacement(
                        order_id="resting-2",
                        order=FuturesLimitOrderAction(
                            exchange=exchange,
                            symbol="BTC/USDT",
                            side=OrderSide.SELL,
                            quantity=1.0,
                            price=100.0,
                            is_exit=True,
                        ),
                    ),
                ],
            ),
            logging.ERROR,
            id="a modification holding an exit",
        ),
    ],
)
async def test_a_limit_order_or_a_batch_given_up_on_is_levelled_by_its_orders(
    action_of, level, caplog
):
    mock_exchange = AsyncMock(spec=FuturesExchangeProtocol)
    mock_exchange.place_limit_order.side_effect = ExchangeTransientError("502")
    mock_exchange.place_orders.side_effect = ExchangeTransientError("502")
    mock_exchange.modify_orders.side_effect = ExchangeTransientError("502")

    with caplog.at_level(logging.WARNING):
        await execute_trading_actions(
            [action_of(mock_exchange)], max_attempts=2, base_delay=0.0
        )

    skip = next(
        record for record in caplog.records if "skipped after" in record.message
    )
    assert skip.levelno == level


@patch(
    "robottraderslab_core._internal.retry.random.uniform",
    side_effect=lambda low, high: high,
)
@patch("robottraderslab_core._internal.retry.asyncio.sleep", new_callable=AsyncMock)
async def test_respects_custom_retry_params(mock_sleep, mock_uniform):
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    mock_exchange.place_market_order = AsyncMock(
        side_effect=ExchangeTransientError("502")
    )

    action = FuturesMarketOrderAction(
        exchange=mock_exchange,
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        quantity=1.0,
    )

    await execute_trading_actions(
        [action],
        max_attempts=2,
        base_delay=5.0,
    )

    assert mock_exchange.place_market_order.call_count == 2
    mock_sleep.assert_called_once_with(5.0)


@dataclass(kw_only=True, slots=True)
class RecordedAction(BaseExchangeAction):
    label: str
    log: list[str]
    started: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event | None = None
    error: Exception | None = None

    async def execute(self) -> ActionResult:
        self.log.append(f"start {self.label}")
        self.started.set()
        if self.release is not None:
            await self.release.wait()
        if self.error is not None:
            raise self.error
        self.log.append(f"end {self.label}")
        return ActionResult()


class TestDeclaredDependencies:
    BTC = Symbol.create("BTC/USDT")
    ETH = Symbol.create("ETH/USDT")

    def _book(self, *actions):
        bookkeeper = BookKeeper()
        for action, after in actions:
            bookkeeper.add(action, after=after)
        return bookkeeper

    async def test_independent_actions_run_at_the_same_time(self):
        log: list[str] = []
        release = asyncio.Event()
        blocked = RecordedAction(symbol=self.BTC, label="btc", log=log, release=release)
        other = RecordedAction(symbol=self.ETH, label="eth", log=log)
        bookkeeper = self._book((blocked, ()), (other, ()))

        execution = asyncio.create_task(
            execute_trading_actions(
                bookkeeper.list_actions(), declared_waits=bookkeeper.declared_waits()
            )
        )
        await other.started.wait()
        release.set()
        await execution

        assert log == ["start btc", "start eth", "end eth", "end btc"]

    async def test_dependent_action_waits_for_what_it_declared(self):
        log: list[str] = []
        first = RecordedAction(symbol=self.BTC, label="cancel", log=log)
        second = RecordedAction(symbol=self.BTC, label="place", log=log)
        bookkeeper = self._book((first, ()), (second, first))

        await execute_trading_actions(
            bookkeeper.list_actions(), declared_waits=bookkeeper.declared_waits()
        )

        assert log == ["start cancel", "end cancel", "start place", "end place"]

    async def test_dependent_action_starts_once_a_slow_action_it_follows_ends(self):
        log: list[str] = []
        release = asyncio.Event()
        first = RecordedAction(
            symbol=self.BTC, label="cancel", log=log, release=release
        )
        second = RecordedAction(symbol=self.BTC, label="place", log=log)
        bookkeeper = self._book((first, ()), (second, first))

        execution = asyncio.create_task(
            execute_trading_actions(
                bookkeeper.list_actions(), declared_waits=bookkeeper.declared_waits()
            )
        )
        await first.started.wait()
        release.set()
        await execution

        assert log == ["start cancel", "end cancel", "start place", "end place"]

    async def test_action_waits_for_every_declared_dependency(self):
        log: list[str] = []
        first = RecordedAction(symbol=self.BTC, label="btc", log=log)
        second = RecordedAction(symbol=self.ETH, label="eth", log=log)
        last = RecordedAction(symbol=self.BTC, label="place", log=log)
        bookkeeper = self._book((first, ()), (second, ()), (last, [first, second]))

        await execute_trading_actions(
            bookkeeper.list_actions(), declared_waits=bookkeeper.declared_waits()
        )

        assert log.index("start place") > log.index("end eth")
        assert log.index("start place") > log.index("end btc")

    async def test_undeclared_action_waits_for_everything_before_it(self):
        log: list[str] = []
        independent = RecordedAction(symbol=self.BTC, label="btc", log=log)
        undeclared = RecordedAction(symbol=self.ETH, label="eth", log=log)
        bookkeeper = self._book((independent, ()), (undeclared, None))

        await execute_trading_actions(
            bookkeeper.list_actions(), declared_waits=bookkeeper.declared_waits()
        )

        assert log == ["start btc", "end btc", "start eth", "end eth"]

    async def test_rejected_dependency_does_not_block_its_followers(self):
        log: list[str] = []
        rejected = RecordedAction(
            symbol=self.BTC,
            label="cancel",
            log=log,
            error=ExchangeRecoverableError("no order"),
        )
        follower = RecordedAction(symbol=self.BTC, label="place", log=log)
        bookkeeper = self._book((rejected, ()), (follower, rejected))

        await execute_trading_actions(
            bookkeeper.list_actions(), declared_waits=bookkeeper.declared_waits()
        )

        assert "end place" in log

    async def test_critical_error_waits_for_the_actions_in_flight(self):
        log: list[str] = []
        release = asyncio.Event()
        critical = RecordedAction(
            symbol=self.BTC,
            label="btc",
            log=log,
            error=ExchangeCriticalError("auth"),
        )
        slow = RecordedAction(symbol=self.ETH, label="eth", log=log, release=release)
        bookkeeper = self._book((critical, ()), (slow, ()))

        execution = asyncio.create_task(
            execute_trading_actions(
                bookkeeper.list_actions(), declared_waits=bookkeeper.declared_waits()
            )
        )
        await slow.started.wait()
        release.set()

        with pytest.raises(ExchangeCriticalError):
            await execution

        assert "end eth" in log


async def test_an_accepted_limit_order_is_reported_as_placed():
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    mock_exchange.place_limit_order = AsyncMock(
        return_value=PlacedOrder(order_id="venue-1")
    )
    action = FuturesLimitOrderAction(
        exchange=mock_exchange,
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        quantity=1.0,
        price=90_000.0,
    )
    placement_callback = AsyncMock()

    for post_callback in await execute_trading_actions(
        [action], on_order_placed=[placement_callback]
    ):
        await post_callback()

    placement_callback.assert_awaited_once_with(
        OrderPlacement(
            order_id="venue-1",
            symbol=Symbol.create("BTC/USDT"),
            side=OrderSide.BUY,
            quantity=1.0,
            kind="limit",
            price=90_000.0,
            client_order_id=action.client_order_id,
        )
    )


async def test_an_order_the_venue_rejected_is_not_reported_as_placed():
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    mock_exchange.place_limit_order = AsyncMock(
        side_effect=ExchangeRecoverableError("rejected")
    )
    action = FuturesLimitOrderAction(
        exchange=mock_exchange,
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        quantity=1.0,
        price=90_000.0,
    )
    placement_callback = AsyncMock()

    for post_callback in await execute_trading_actions(
        [action], on_order_placed=[placement_callback]
    ):
        await post_callback()

    placement_callback.assert_not_awaited()


async def test_a_fill_carries_the_id_the_venue_reports():
    plugin_fill = VenueFill(
        order_id="venue-1",
        symbol=Symbol.create("BTC/USDT"),
        side=OrderSide.BUY,
        quantity=1.0,
        client_order_id="chosen-by-the-caller",
    )
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    mock_exchange.place_market_order = AsyncMock(
        return_value=PlacedOrder(
            order_id="venue-1",
            get_fill=AsyncMock(return_value=plugin_fill),
        )
    )
    action = FuturesMarketOrderAction(
        exchange=mock_exchange,
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        quantity=1.0,
    )
    fill_callback = AsyncMock()

    for post_callback in await execute_trading_actions(
        [action], on_order_filled=[fill_callback]
    ):
        await post_callback()

    reported = fill_callback.await_args.args[0]
    assert reported.client_order_id == "chosen-by-the-caller"


async def test_a_placement_and_its_fill_carry_one_client_order_id():
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    action = FuturesLimitOrderAction(
        exchange=mock_exchange,
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        quantity=1.0,
        price=90_000.0,
    )
    plugin_fill = VenueFill(
        order_id="venue-1",
        symbol=Symbol.create("BTC/USDT"),
        side=OrderSide.BUY,
        quantity=1.0,
        client_order_id=action.client_order_id,
    )
    mock_exchange.place_limit_order = AsyncMock(
        return_value=PlacedOrder(
            order_id="venue-1",
            get_fill=AsyncMock(return_value=plugin_fill),
        )
    )
    placement_callback = AsyncMock()
    fill_callback = AsyncMock()

    for post_callback in await execute_trading_actions(
        [action],
        on_order_filled=[fill_callback],
        on_order_placed=[placement_callback],
    ):
        await post_callback()

    placement = placement_callback.await_args.args[0]
    fill = fill_callback.await_args.args[0]
    assert placement.client_order_id == fill.client_order_id == action.client_order_id


async def test_a_placement_and_its_fill_carry_the_reason_the_strategy_gave():
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    action = FuturesMarketOrderAction(
        exchange=mock_exchange,
        symbol="BTC/USDT",
        side=OrderSide.SELL,
        quantity=1.0,
        reason="impulse long exit",
    )
    plugin_fill = VenueFill(
        order_id="venue-1",
        symbol=Symbol.create("BTC/USDT"),
        side=OrderSide.SELL,
        quantity=1.0,
    )
    mock_exchange.place_market_order = AsyncMock(
        return_value=PlacedOrder(
            order_id="venue-1",
            get_fill=AsyncMock(return_value=plugin_fill),
        )
    )
    placement_callback = AsyncMock()
    fill_callback = AsyncMock()

    for post_callback in await execute_trading_actions(
        [action],
        on_order_filled=[fill_callback],
        on_order_placed=[placement_callback],
    ):
        await post_callback()

    placement = placement_callback.await_args.args[0]
    fill = fill_callback.await_args.args[0]
    assert placement.reason == fill.reason == "impulse long exit"


async def test_a_fill_with_no_venue_client_order_id_carries_the_placed_one():
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    action = FuturesMarketOrderAction(
        exchange=mock_exchange,
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        quantity=1.0,
    )
    plugin_fill = VenueFill(
        order_id="venue-1",
        symbol=Symbol.create("BTC/USDT"),
        side=OrderSide.BUY,
        quantity=1.0,
    )
    mock_exchange.place_market_order = AsyncMock(
        return_value=PlacedOrder(
            order_id="venue-1",
            get_fill=AsyncMock(return_value=plugin_fill),
        )
    )
    placement_callback = AsyncMock()
    fill_callback = AsyncMock()

    for post_callback in await execute_trading_actions(
        [action],
        on_order_filled=[fill_callback],
        on_order_placed=[placement_callback],
    ):
        await post_callback()

    assert fill_callback.await_args.args[0].client_order_id == action.client_order_id


async def test_a_client_order_id_the_venue_reports_on_a_fill_is_kept():
    mock_exchange = Mock(spec=FuturesExchangeProtocol)
    action = FuturesMarketOrderAction(
        exchange=mock_exchange,
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        quantity=1.0,
    )
    plugin_fill = VenueFill(
        order_id="venue-1",
        symbol=Symbol.create("BTC/USDT"),
        side=OrderSide.BUY,
        quantity=1.0,
        client_order_id="reported-by-the-venue",
    )
    mock_exchange.place_market_order = AsyncMock(
        return_value=PlacedOrder(
            order_id="venue-1",
            get_fill=AsyncMock(return_value=plugin_fill),
        )
    )
    fill_callback = AsyncMock()

    for post_callback in await execute_trading_actions(
        [action], on_order_filled=[fill_callback]
    ):
        await post_callback()

    assert fill_callback.await_args.args[0].client_order_id == "reported-by-the-venue"


@dataclass(kw_only=True, slots=True)
class Answering(BaseExchangeAction):
    answer: ActionResult | Exception

    async def execute(self) -> ActionResult:
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def answering(answer: ActionResult | Exception) -> Answering:
    return Answering(symbol=Symbol.create("BTC/USDT:USDT"), answer=answer)


async def test_a_setting_the_venue_refuses_is_not_carried_out():
    refused = answering(ExchangeRecoverableError("40754 refused"))

    carried_out = await execute_setting(refused)

    assert carried_out is False


async def test_a_setting_the_venue_accepts_is_carried_out():
    accepted = answering(ActionResult())

    carried_out = await execute_setting(accepted)

    assert carried_out is True


@dataclass(kw_only=True, slots=True)
class Misanswering(BaseExchangeAction):
    answer: object

    async def execute(self) -> ActionResult:
        return cast(ActionResult, self.answer)


def misanswering(answer: object) -> Misanswering:
    return Misanswering(symbol=Symbol.create("BTC/USDT:USDT"), answer=answer)


async def test_a_setting_answered_with_no_action_result_is_not_carried_out():
    misanswered = misanswering(SimpleNamespace(orders=()))

    carried_out = await execute_setting(misanswered)

    assert carried_out is False


async def test_an_action_answered_with_no_action_result_leaves_no_callback():
    misanswered = misanswering({"orders": []})

    callbacks = await execute_trading_actions([misanswered])

    assert callbacks == []
