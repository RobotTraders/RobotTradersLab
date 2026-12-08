import asyncio
import itertools
from collections.abc import Awaitable, Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, override

from robottraderslab import Symbol
from robottraderslab.backtester.simulator import (
    CacheFillRecorder,
    FeeRates,
    FuturesSimulationEngine,
    LimitOrder,
    MarketOrder,
    SimulatedFuturesExchange,
    fee_model_for,
)
from robottraderslab.exchanges import PositionSide, PositionSnapshot
from robottraderslab.futures import (
    BatchableOrder,
    FuturesAccount,
    FuturesExchangeBase,
    FuturesExchangeProtocol,
    FuturesOrderBuilder,
)
from robottraderslab.planner import plan_sends
from robottraderslab.strategies import (
    AccountSnapshot,
    AccountSnapshots,
    BookKeeper,
    StrategyRequirements,
)
from robottraderslab_core.engine import execute_trading_actions, read_instruments
from robottraderslab_core.exceptions import ExchangeTransientError
from robottraderslab_core.exchanges import (
    Instrument,
    OrderRequest,
    OrderSide,
    PlacedOrder,
    PlacementReserve,
)

HELD = 3.0
ORDER_QUANTITY = 1.0
NETTED_SHORT_SHARE = 2.0
FAR_ABOVE_THE_MARKET = 900_000.0
FAR_BELOW_THE_MARKET = 1_000.0
ANSWER_LATENCY_SECONDS = 0.001
BTC_USDT = Symbol.create("BTC/USDT:USDT")
ETH_USDT = Symbol.create("ETH/USDT:USDT")
FIRST_PROFILE = "1d-a"
SECOND_PROFILE = "1d-b"


class WireKind(StrEnum):
    MARKET = "market"
    LIMIT = "limit"
    TRIGGER = "trigger"


@dataclass(frozen=True, kw_only=True)
class SentOrder:
    """One order as a request to the venue carries it, the symbol in the venue's own name."""

    symbol: str
    side: OrderSide
    reduce_only: bool
    kind: WireKind
    client_order_id: str

    @property
    def is_reduce_only_market(self) -> bool:
        return self.reduce_only and self.kind is WireKind.MARKET


@dataclass(frozen=True, kw_only=True)
class WireOrder:
    """One order that reached the wire.

    Attributes:
        request: Number of the request it came in, the requests counted in the
            order they were sent.
        place: Its place in that request.
        answered_before: Number of the first request sent after its request
            was answered, so a request numbered at or above it was sent once
            this one had its answer.
        failed: Whether its request was answered with a transient error.
    """

    sent: SentOrder
    request: int
    place: int
    answered_before: int
    failed: bool


class WireLog:
    """The requests that reached a venue, in the order they were sent.

    Armed with `fail_first_exit`, it answers the first request carrying a
    reduce-only market order with the venue's transient error.
    """

    def __init__(self, *, fail_first_exit: bool) -> None:
        self._fail_first_exit = fail_first_exit
        self._requests: list[list[SentOrder]] = []
        self._answered_before: dict[int, int] = {}
        self._failed: set[int] = set()

    async def carry(
        self, orders: Sequence[SentOrder], transient_error: ExchangeTransientError
    ) -> None:
        """Send the orders as one request, answered after a timer.

        Every task ready to run reaches its next wait on the network before
        the timer fires, however many awaits deep it sends, so a request
        sent while this one is in flight is recorded as sent before its
        answer. The request armed to fail spends the arming.

        Raises:
            ExchangeTransientError: The error given, on the request armed to fail.
        """
        request = self._send(orders)
        await asyncio.sleep(ANSWER_LATENCY_SECONDS)
        self._answer(request, transient_error)

    def carry_at_once(
        self, orders: Sequence[SentOrder], transient_error: ExchangeTransientError
    ) -> None:
        """Send the orders as one request answered before anything else runs.

        The request armed to fail spends the arming.

        Raises:
            ExchangeTransientError: The error given, on the request armed to fail.
        """
        self._answer(self._send(orders), transient_error)

    def orders(self) -> list[WireOrder]:
        return list(
            itertools.chain.from_iterable(
                self._orders_of(request) for request in range(len(self._requests))
            )
        )

    def _send(self, orders: Sequence[SentOrder]) -> int:
        self._requests.append(list(orders))
        return len(self._requests) - 1

    def _answer(self, request: int, transient_error: ExchangeTransientError) -> None:
        self._answered_before[request] = len(self._requests)
        if self._fail_first_exit and any(
            order.is_reduce_only_market for order in self._requests[request]
        ):
            self._fail_first_exit = False
            self._failed.add(request)
            raise transient_error

    def _orders_of(self, request: int) -> list[WireOrder]:
        return [
            WireOrder(
                sent=sent,
                request=request,
                place=place,
                answered_before=self._answered_before[request],
                failed=request in self._failed,
            )
            for place, sent in enumerate(self._requests[request])
        ]


@dataclass(frozen=True, kw_only=True)
class WiredVenue:
    """An implementation of `place_orders` and the log of what it sent."""

    exchange: FuturesExchangeProtocol
    symbols: tuple[Symbol, Symbol]
    wire: WireLog


@dataclass(frozen=True, kw_only=True)
class Scenario:
    """A batch booked on symbols each holding a long of three contracts.

    Attributes:
        symbol_count: How many of the venue's symbols the batch trades.
        failed_requests: How many requests the venue answers with a
            transient error.
        orders: The batch, in the order the strategy lists it.
        handed_exit_first: Whether the list `place_orders` is handed starts
            with a reduce-only market order; when it does not, only the
            implementation's own ordering puts the exit first on the wire.
        planned: Whether the engine's planner orders the batch before it is
            sent, as the live runner does; when it does not, the list goes to
            `place_orders` as the strategy booked it.
    """

    name: str
    symbol_count: int
    failed_requests: int
    order_count: int
    orders: Callable[[FuturesAccount, Sequence[Symbol]], list[FuturesOrderBuilder]]
    handed_exit_first: bool = True
    planned: bool = True


class HandedBatches:
    """An implementation of `place_orders`, recording each list the engine hands it.

    Every other attribute is the implementation's own.
    """

    def __init__(self, exchange: FuturesExchangeProtocol) -> None:
        self.batches: list[list[OrderRequest]] = []
        self._exchange = exchange

    def __getattr__(self, name: str) -> Any:
        return getattr(self._exchange, name)

    async def place_orders(
        self, requests: Sequence[OrderRequest]
    ) -> list[PlacedOrder | None]:
        self.batches.append(list(requests))
        return await self._exchange.place_orders(requests)


async def send_booked(
    account: FuturesAccount,
    held: Sequence[Symbol],
    orders: Iterable[BatchableOrder],
    *,
    planned: bool = True,
) -> None:
    """Book the orders as one batch and send them as the live runner does.

    The account declares the symbols held, each holding a long of three
    contracts.
    """
    requirements = StrategyRequirements()
    requirements.account.add(account, symbols=list(held), positions=True)
    await read_instruments(requirements.account)
    bookkeeper = BookKeeper()
    bookkeeper.add(account.place_orders(orders))
    if planned:
        await plan_sends(requirements, _holding(account, held), bookkeeper)
    await execute_trading_actions(
        bookkeeper.list_actions(),
        declared_waits=bookkeeper.declared_waits(),
        base_delay=0.0,
    )


def assert_reduce_only_market_orders_first(wire: Sequence[WireOrder]) -> None:
    """Assert that each symbol's reduce-only market orders reached the venue first.

    In each attempt, which a request answered with a transient error ends,
    every reduce-only market order of a symbol stands before every other
    order of that symbol, and when the two travel in different requests, the
    request carrying the reduce-only market order was answered before the
    other was sent. Orders of different symbols are not ordered.

    Args:
        wire: The wire's orders, request by request, in the order the
            requests were sent.
    """
    for attempt in _attempts(wire):
        for exit_order, other in _pairs_on_one_symbol(attempt):
            assert (exit_order.request, exit_order.place) < (
                other.request,
                other.place,
            ), f"{_described(other)} went ahead of {_described(exit_order)}"
            if other.request != exit_order.request:
                assert other.request >= exit_order.answered_before, (
                    f"{_described(other)} was sent before "
                    f"{_described(exit_order)} had its answer"
                )


def leads_with_a_market_exit(requests: Sequence[OrderRequest]) -> bool:
    first = requests[0]
    return (
        first.reduce_only and first.limit_price is None and first.trigger_price is None
    )


def placed_client_order_ids(wire: Iterable[WireOrder]) -> list[str]:
    return [order.sent.client_order_id for order in wire if not order.failed]


def symbols_exited_at_market(wire: Iterable[WireOrder]) -> set[str]:
    return {
        order.sent.symbol
        for order in wire
        if order.sent.is_reduce_only_market and not order.failed
    }


def failed_client_order_ids(wire: Iterable[WireOrder]) -> set[str]:
    return {order.sent.client_order_id for order in wire if order.failed}


def failed_request_count(wire: Iterable[WireOrder]) -> int:
    return len({order.request for order in wire if order.failed})


def one_symbol(
    account: FuturesAccount, symbols: Sequence[Symbol]
) -> list[FuturesOrderBuilder]:
    symbol = symbols[0]
    return [
        _entry(account, symbol),
        _resting_exit(account, symbol),
        _market_exit(account, symbol),
        _resting_entry(account, symbol),
    ]


def two_symbols(
    account: FuturesAccount, symbols: Sequence[Symbol]
) -> list[FuturesOrderBuilder]:
    first, second = symbols
    return [
        _entry(account, first),
        _entry(account, second),
        _resting_exit(account, first),
        _resting_exit(account, second),
        _resting_entry(account, first),
        _resting_entry(account, second),
        _market_exit(account, first),
        _market_exit(account, second),
    ]


def netted_exits(
    account: FuturesAccount, symbols: Sequence[Symbol]
) -> list[FuturesOrderBuilder]:
    """A short share's plain exit of 2, then a long share's reduce-only exit of 1, on a net long of three contracts, as one list.

    Handed to `place_orders` as listed, the plain buy comes first, so only
    the implementation's own ordering sends the reduce-only sell ahead of it.
    """
    symbol = symbols[0]
    return [
        account.short_exit(symbol, NETTED_SHORT_SHARE, reduce_only=False).tag(
            SECOND_PROFILE
        ),
        account.long_exit(symbol, ORDER_QUANTITY).tag(FIRST_PROFILE),
    ]


SCENARIOS = [
    Scenario(
        name="W1",
        symbol_count=1,
        failed_requests=0,
        order_count=4,
        orders=one_symbol,
    ),
    Scenario(
        name="W2",
        symbol_count=2,
        failed_requests=0,
        order_count=8,
        orders=two_symbols,
    ),
    Scenario(
        name="W3",
        symbol_count=1,
        failed_requests=1,
        order_count=4,
        orders=one_symbol,
    ),
    Scenario(
        name="W4",
        symbol_count=1,
        failed_requests=0,
        order_count=2,
        orders=netted_exits,
        handed_exit_first=False,
        planned=False,
    ),
]


class _CoreFallbackVenue(FuturesExchangeBase):
    """A venue placing one order per request, which inherits `place_orders`."""

    def __init__(self, wire: WireLog) -> None:
        self._wire = wire

    async def get_instrument(self, symbol: Symbol) -> Instrument:
        return Instrument(
            quantity_step=ORDER_QUANTITY,
            minimum_order_value=None,
            maximum_leverage=None,
            maximum_order_quantity=None,
            maximum_market_order_quantity=None,
        )

    async def place_market_order(
        self,
        symbol: Symbol,
        side: OrderSide,
        quantity: float,
        reduce_only: bool = False,
        client_order_id: str | None = None,
        trigger_price: float | None = None,
        **kwargs: Any,
    ) -> PlacedOrder:
        kind = WireKind.MARKET if trigger_price is None else WireKind.TRIGGER
        return await self._place(symbol, side, reduce_only, kind, client_order_id)

    async def place_limit_order(
        self,
        symbol: Symbol,
        side: OrderSide,
        quantity: float,
        price: float,
        reduce_only: bool = False,
        client_order_id: str | None = None,
        trigger_price: float | None = None,
        **kwargs: Any,
    ) -> PlacedOrder:
        kind = WireKind.LIMIT if trigger_price is None else WireKind.TRIGGER
        return await self._place(symbol, side, reduce_only, kind, client_order_id)

    async def _place(
        self,
        symbol: Symbol,
        side: OrderSide,
        reduce_only: bool,
        kind: WireKind,
        client_order_id: str | None,
    ) -> PlacedOrder:
        sent = SentOrder(
            symbol=str(symbol),
            side=side,
            reduce_only=reduce_only,
            kind=kind,
            client_order_id=str(client_order_id),
        )
        await self._wire.carry([sent], ExchangeTransientError("timeout"))
        return PlacedOrder(order_id=f"id-{client_order_id}")


class _WiredSimulationEngine(FuturesSimulationEngine):
    """The simulator's market, logging each order the simulator hands it."""

    def __init__(self, wire: WireLog) -> None:
        super().__init__(
            initial_balance={"USDT": 1_000_000.0},
            fee_rates=FeeRates(maker=0.0, taker=0.0),
            margin_currency="USDT",
            fee_model=fee_model_for("cost", PlacementReserve()),
            fill_recorder=CacheFillRecorder(),
        )
        self._wire = wire

    @override
    def add_order(self, order: Any) -> None:
        self._wire.carry_at_once([_simulated(order)], ExchangeTransientError("timeout"))
        super().add_order(order)


async def _core_fallback_venue(wire: WireLog) -> WiredVenue:
    return WiredVenue(
        exchange=_CoreFallbackVenue(wire), symbols=(BTC_USDT, ETH_USDT), wire=wire
    )


async def _simulator_venue(wire: WireLog) -> WiredVenue:
    exchange = SimulatedFuturesExchange(
        _WiredSimulationEngine(wire), CacheFillRecorder()
    )
    return WiredVenue(exchange=exchange, symbols=(BTC_USDT, ETH_USDT), wire=wire)


ENGINE_SIDE_VENUES: dict[str, Callable[[WireLog], Awaitable[WiredVenue]]] = {
    "core fallback": _core_fallback_venue,
    "simulator": _simulator_venue,
}


def _simulated(order: LimitOrder | MarketOrder) -> SentOrder:
    return SentOrder(
        symbol=str(order.symbol),
        side=order.side,
        reduce_only=order.reduce_only,
        kind=WireKind.MARKET if isinstance(order, MarketOrder) else WireKind.LIMIT,
        client_order_id=str(order.client_order_id),
    )


def _attempts(wire: Sequence[WireOrder]) -> Iterator[list[WireOrder]]:
    attempt: list[WireOrder] = []
    for request, orders in itertools.groupby(wire, key=lambda order: order.request):
        request_orders = list(orders)
        attempt.extend(request_orders)
        if request_orders[0].failed:
            yield attempt
            attempt = []
    yield attempt


def _pairs_on_one_symbol(
    attempt: Sequence[WireOrder],
) -> list[tuple[WireOrder, WireOrder]]:
    exits = [order for order in attempt if order.sent.is_reduce_only_market]
    others = [order for order in attempt if not order.sent.is_reduce_only_market]
    return [
        (exit_order, other)
        for exit_order, other in itertools.product(exits, others)
        if exit_order.sent.symbol == other.sent.symbol
    ]


def _described(order: WireOrder) -> str:
    sent = order.sent
    reduce_only = "reduce-only " if sent.reduce_only else ""
    return (
        f"the {reduce_only}{sent.kind} {sent.side} {sent.client_order_id} of "
        f"{sent.symbol} (request {order.request}, place {order.place})"
    )


def _entry(account: FuturesAccount, symbol: Symbol) -> FuturesOrderBuilder:
    return account.long_entry(symbol, ORDER_QUANTITY).tag(SECOND_PROFILE)


def _resting_exit(account: FuturesAccount, symbol: Symbol) -> FuturesOrderBuilder:
    return (
        account.long_exit(symbol, ORDER_QUANTITY)
        .limit(FAR_ABOVE_THE_MARKET)
        .tag(FIRST_PROFILE)
    )


def _market_exit(account: FuturesAccount, symbol: Symbol) -> FuturesOrderBuilder:
    return account.long_exit(symbol, ORDER_QUANTITY).tag(FIRST_PROFILE)


def _resting_entry(account: FuturesAccount, symbol: Symbol) -> FuturesOrderBuilder:
    return (
        account.long_entry(symbol, ORDER_QUANTITY)
        .limit(FAR_BELOW_THE_MARKET)
        .tag(SECOND_PROFILE)
    )


def _holding(account: FuturesAccount, held: Iterable[Symbol]) -> AccountSnapshots:
    return AccountSnapshots(
        {
            account.name: AccountSnapshot(
                account_name=account.name,
                positions={symbol: _long(symbol) for symbol in held},
                open_orders=[],
                executions=[],
            )
        }
    )


def _long(symbol: Symbol) -> PositionSnapshot:
    return PositionSnapshot(
        symbol=symbol,
        side=PositionSide.LONG,
        quantity=HELD,
        average_entry_price=100.0,
        entry_time=datetime(2026, 1, 1, tzinfo=UTC),
        leverage=1.0,
        liquidation_price=1.0,
        stop_loss_price=None,
        take_profit_price=None,
    )
