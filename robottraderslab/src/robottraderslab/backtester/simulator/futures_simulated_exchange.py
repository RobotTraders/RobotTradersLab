import logging
import math
from collections.abc import Iterable, Sequence
from datetime import datetime
from functools import partial
from typing import Any, Self, cast

from robottraderslab._internal import is_trailing_share
from robottraderslab_core import Symbol
from robottraderslab_core.engine import DEFAULT_FEE_MODE, FeeMode, to_quantity
from robottraderslab_core.exceptions import (
    BotCriticalError,
    ExchangeRecoverableError,
    NoOpenPositionError,
)
from robottraderslab_core.exchanges import (
    NO_VENUE_PARAMS,
    AccountState,
    AccountStateRequest,
    Balance,
    Currency,
    Execution,
    FuturesCapabilities,
    FuturesExchangeProtocol,
    Instrument,
    MarginMode,
    MarginSettings,
    OrderModifyRequest,
    OrderProtocol,
    OrderRequest,
    OrderSide,
    PlacedOrder,
    PlacementReserve,
    PositionSnapshot,
    Quote,
    StopLoss,
    TakeProfit,
    TimeInForce,
    TriggerType,
    VenueFill,
    VenueParams,
    replace_trailing_stops,
    replace_trailing_stops_with,
)
from robottraderslab_core.futures import modify_in_order, place_in_order

from .fees import FeeRates, fee_model_for
from .fill_recorder import CacheFillRecorder
from .futures_simulation_engine import FuturesSimulationEngine
from .order_models import (
    LimitOrder,
    MarketOrder,
    StopLossOrder,
    TakeProfitOrder,
)
from .quantities import to_floored_step_count

logger = logging.getLogger(__name__)

_INSTRUMENT = Instrument(
    quantity_step=to_quantity(1),
    minimum_order_value=None,
    maximum_leverage=None,
    maximum_order_quantity=None,
    maximum_market_order_quantity=None,
)


class SimulatedFuturesExchange(FuturesExchangeProtocol):
    """Delegates every operation to the simulation engine driving it.

    A level is reached when a candle's prices reach it, whatever price the
    trigger watches on a venue, so the simulator offers every trigger type. It
    holds a trailing stop as a venue does, trailing it inside each candle.
    """

    capabilities = FuturesCapabilities(
        reserves_margin_on_resting_limit_orders=True,
        places_trailing_stop_orders=True,
        trigger_types=frozenset(TriggerType),
    )

    def __init__(
        self,
        simulation_engine: FuturesSimulationEngine,
        fill_recorder: CacheFillRecorder,
    ):
        self.simulation_engine = simulation_engine
        self.fill_recorder = fill_recorder
        self.placement_reserve_rate = simulation_engine.placement_reserve_rate

    @classmethod
    def create_from_settings(
        cls,
        *,
        initial_balance: dict[Currency, float],
        maker_fee_rate: float,
        taker_fee_rate: float,
        fee_mode: FeeMode = DEFAULT_FEE_MODE,
        placement_reserve: PlacementReserve = PlacementReserve(),
        **_kwargs: Any,
    ) -> Self:
        """
        Args:
            fee_mode: Whether a fill's fee comes out of the position it opens
                or is debited beside it as cash.
            placement_reserve: What the modelled venue holds back at placement
                beyond the margin and the fee.

        Raises:
            ValueError: If the initial balance names more than one currency.
        """
        if len(initial_balance) != 1:
            raise ValueError("Futures market needs only one margin currency balance")
        margin_currency = list(initial_balance.keys())[0]

        fill_recorder = CacheFillRecorder()
        simulation_engine = FuturesSimulationEngine(
            initial_balance=initial_balance,
            fee_rates=FeeRates(maker=maker_fee_rate, taker=taker_fee_rate),
            fill_recorder=fill_recorder,
            margin_currency=margin_currency,
            fee_model=fee_model_for(fee_mode, placement_reserve),
        )
        return cls(simulation_engine, fill_recorder)

    def placement_requirement_rate(self, leverage: float) -> float:
        return self.simulation_engine.placement_requirement_rate(leverage)

    async def get_account_state(
        self, request: AccountStateRequest, executions_since: datetime
    ) -> AccountState:
        """Every read answers from memory and nothing moves between two reads
        of a candle, so the reads follow one another with no retry.
        """
        symbols = request.symbols
        positions = (
            await self.get_open_positions(symbols) if request.reads_positions else None
        )
        return AccountState(
            positions=positions,
            open_orders=(
                await self.get_open_orders(symbols) if request.open_orders else None
            ),
            balances=await self.get_balances(symbols) if request.balances else None,
            margin_settings=(
                await self.get_margin_settings(symbols)
                if request.margin_settings
                else None
            ),
            equities={
                currency: await self.get_equity(currency) for currency in request.equity
            },
            conversion_rates=await self._conversion_rates(request),
            executions=(
                await self.get_executions_since(executions_since, symbols)
                if request.executions
                else None
            ),
        )

    async def get_balances(self, symbols: Iterable[Symbol]) -> dict[Currency, Balance]:
        return self.simulation_engine.get_balances()

    async def get_equity(self, currency: Currency) -> float:
        return self.simulation_engine.get_equity(currency)

    async def get_margin_settings(
        self, symbols: Iterable[Symbol]
    ) -> dict[Symbol, MarginSettings]:
        """Return isolated margin at the engine's tracked leverage; the
        simulator does not model cross margin.
        """
        return {
            symbol: MarginSettings(
                leverage=self.simulation_engine.get_symbol_leverage(symbol),
                margin_mode=MarginMode.ISOLATED,
            )
            for symbol in symbols
        }

    async def get_open_orders(
        self, symbols: Iterable[Symbol], *, with_triggers: bool = False
    ) -> list[OrderProtocol]:
        """The simulation engine keeps trigger entries among its open orders."""
        scope = set(symbols)
        orders = self.simulation_engine.open_orders
        return cast(
            list[OrderProtocol], [order for order in orders if order.symbol in scope]
        )

    async def get_open_positions(
        self, symbols: Iterable[Symbol], *, with_protections: bool = False
    ) -> dict[Symbol, PositionSnapshot]:
        if with_protections:
            return self.simulation_engine.protected_positions()
        return self.simulation_engine.open_positions

    async def get_instrument(self, symbol: Symbol) -> Instrument:
        """Every symbol trades under the same rules, so a symbol with no candle
        seen has them too.
        """
        return _INSTRUMENT

    async def get_price_increment(self, symbol: Symbol, price: float) -> float:
        """A candle fills at any price."""
        self.simulation_engine.require_listed(symbol)
        return math.ulp(price)

    async def get_quote(self, symbol: Symbol) -> Quote:
        """A candle holds no book and no trade, so its close stands for the bid,
        the ask and the last price.
        """
        close = self.simulation_engine.get_last_price(symbol)
        return Quote(bid=close, ask=close, last=close)

    async def round_price(self, symbol: Symbol, price: float) -> float:
        """A candle fills at any price."""
        self.simulation_engine.require_listed(symbol)
        return price

    async def round_quantity(self, symbol: Symbol, quantity: float) -> float:
        self.simulation_engine.require_listed(symbol)
        return to_quantity(to_floored_step_count(quantity))

    async def get_quote_conversion_rate(self, symbol: Symbol) -> float:
        """Rate converting the symbol's quote currency into the margin currency."""
        return self.simulation_engine.quote_conversion_rate(symbol)

    async def get_executions_since(
        self, since: datetime, symbols: Iterable[Symbol]
    ) -> list[Execution]:
        """Return every fill the run recorded, in booking order; recorded only
        when an account declared executions.
        """
        return self.simulation_engine.get_executions_since(since)

    async def set_leverage(self, symbol: Symbol, leverage: float) -> None:
        """
        Args:
            leverage: Leverage value, must be >= 1.0.

        Raises:
            ValueError: If leverage < 1.0
        """
        self.simulation_engine.set_symbol_leverage(symbol, leverage)

    async def set_margin_mode(self, symbol: Symbol, margin_mode: MarginMode) -> None:
        """The simulator models isolated margin only, so a cross request is
        warned about and isolated stays in force.
        """
        if margin_mode == MarginMode.CROSS:
            logger.warning(
                f"CROSS margin mode requested for {symbol}. Simulator only supports "
                f"ISOLATED margin for now, continuing with ISOLATED mode."
            )

    async def place_market_order(
        self,
        symbol: Symbol,
        side: OrderSide,
        quantity: float,
        reduce_only: bool = False,
        stop_loss: StopLoss | None = None,
        take_profit: TakeProfit | None = None,
        trigger_price: float | None = None,
        client_order_id: str | None = None,
        params: VenueParams = NO_VENUE_PARAMS,
        trigger_type: TriggerType = TriggerType.DEFAULT,
        reason: str | None = None,
        extra_fields: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> PlacedOrder:
        """
        Args:
            trigger_price: Turns the order into a conditional one that fires
                once the market reaches it from the side of the close it is
                placed at.
            extra_fields: Custom fields to store with fill.

        Raises:
            ExchangeRecoverableError: If the quantity is under one step.
        """
        self._require_one_step(quantity, symbol)
        market_order = MarketOrder(
            symbol=symbol,
            side=side,
            quantity=quantity,
            reduce_only=reduce_only,
            stop_loss=stop_loss,
            take_profit=take_profit,
            reason=reason,
            client_order_id=client_order_id,
            extra_fields=extra_fields,
        )
        if trigger_price is not None:
            return PlacedOrder(
                order_id=self.simulation_engine.add_trigger(
                    market_order, trigger_price, trigger_type
                )
            )
        else:
            self.simulation_engine.add_order(market_order)
            order_id = market_order.order_id

            async def get_fill() -> VenueFill | None:
                return self.simulation_engine.get_last_fills().get(order_id)

            return PlacedOrder(order_id=order_id, get_fill=get_fill)

    async def place_limit_order(
        self,
        symbol: Symbol,
        side: OrderSide,
        quantity: float,
        price: float,
        reduce_only: bool = False,
        stop_loss: StopLoss | None = None,
        take_profit: TakeProfit | None = None,
        trigger_price: float | None = None,
        client_order_id: str | None = None,
        time_in_force: TimeInForce = TimeInForce.GTC,
        params: VenueParams = NO_VENUE_PARAMS,
        trigger_type: TriggerType = TriggerType.DEFAULT,
        reason: str | None = None,
        extra_fields: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> PlacedOrder:
        """
        Args:
            trigger_price: Turns the order into a conditional one that fires
                once the market reaches it from the side of the close it is
                placed at.
            time_in_force: Judged against the close the order is placed at,
                or against the first close its symbol reaches when none is
                known then: an `IOC` order fills there when its price reaches
                it and is cancelled otherwise, a `POST_ONLY` one is refused
                when its price reaches it and rests otherwise.
            extra_fields: Custom fields to store with fill.

        Raises:
            ExchangeRecoverableError: If the quantity is under one step, the
                placement reserve refuses a limit entry, or a `POST_ONLY`
                order would take liquidity at the close it is placed at.
        """
        self._require_one_step(quantity, symbol)
        limit_order = LimitOrder(
            symbol=symbol,
            side=side,
            quantity=quantity,
            limit_price=price,
            time_in_force=time_in_force,
            reduce_only=reduce_only,
            stop_loss=stop_loss,
            take_profit=take_profit,
            reason=reason,
            client_order_id=client_order_id,
            extra_fields=extra_fields,
        )
        if trigger_price is not None:
            order_id = self.simulation_engine.add_trigger(
                limit_order, trigger_price, trigger_type
            )
        else:
            self.simulation_engine.add_order(limit_order)
            order_id = limit_order.order_id

        return PlacedOrder(order_id=order_id)

    async def place_orders(
        self, requests: Sequence[OrderRequest]
    ) -> list[PlacedOrder | None]:
        """Queue each order in turn, the reduce-only market ones first: nothing here waits, so overlap buys nothing."""
        return await place_in_order(self, requests)

    async def modify_orders(
        self, requests: Sequence[OrderModifyRequest]
    ) -> list[PlacedOrder | None]:
        """Reshape each resting order in turn: nothing here waits, so overlap
        buys nothing.
        """
        return await modify_in_order(self, requests)

    async def cancel_order_by_id(self, symbol: Symbol, order_id: str) -> None:
        """Cancel a single open order by id.

        Raises:
            ExchangeRecoverableError: If no order with `order_id` is found.
        """
        if not self.simulation_engine.cancel_order_by_id(symbol, order_id):
            raise ExchangeRecoverableError(f"No open order found with id: {order_id}")

    async def cancel_orders_for_symbol(self, symbol: Symbol) -> None:
        """Cancel all open orders for the symbol."""
        self.simulation_engine.cancel_orders_for_symbol(symbol)

    async def place_trailing_stop_order(
        self,
        symbol: Symbol,
        distance: float,
        activation_price: float | None = None,
        quantity: float | None = None,
        client_order_id: str | None = None,
    ) -> PlacedOrder:
        """Rest a trailing stop on the position and report it among the open orders.

        The stop trails the share of the last price the distance makes.

        Args:
            distance: How far, in the quote currency, the stop stays behind the
                best price reached.
            activation_price: Not held by the simulator; any value is refused.
            quantity: Size the stop closes, in the units of the position's
                quantity; none closes the whole position.
            client_order_id: Carried by the stop the simulator rests.

        Raises:
            NoOpenPositionError: If no open position exists for `symbol`.
            BotCriticalError: If an activation price is given, which the
                simulator does not hold, or the distance is not a share of the
                last price within (0, 1).
        """
        if activation_price is not None:
            raise BotCriticalError(
                f"{symbol}: the simulator holds no activation price on a trailing stop"
            )
        self._get_open_position(symbol)
        share = distance / self.simulation_engine.get_last_price(symbol)
        return await self._rest_trailing_stop(symbol, share, quantity, client_order_id)

    async def update_position_trailing_stop(
        self,
        symbol: Symbol,
        distance: float,
        activation_price: float | None = None,
        quantity: float | None = None,
        client_order_id: str | None = None,
    ) -> PlacedOrder:
        """Rest the new trailing stop, then cancel the others on the symbol.

        Args:
            distance: How far, in the quote currency, the new stop stays behind
                the best price reached.
            activation_price: Not held by the simulator; any value is refused.
            quantity: Size the new stop closes, in the units of the position's
                quantity; none closes the whole position.
            client_order_id: Carried by the new stop the simulator rests.

        Raises:
            NoOpenPositionError: If no open position exists for `symbol`.
            BotCriticalError: If an activation price is given, which the
                simulator does not hold, or the distance is not a share of the
                last price within (0, 1).
        """
        return await replace_trailing_stops(
            self, symbol, distance, activation_price, quantity, client_order_id
        )

    async def update_position_trailing_stop_ratio(
        self,
        symbol: Symbol,
        distance_ratio: float,
        client_order_id: str | None = None,
    ) -> PlacedOrder:
        """Rest the new trailing stop, then cancel the others on the symbol.

        Args:
            client_order_id: Carried by the new stop the simulator rests.

        Raises:
            NoOpenPositionError: If no open position exists for `symbol`.
            BotCriticalError: If the share is not within (0, 1).
        """
        self._get_open_position(symbol)
        return await replace_trailing_stops_with(
            self,
            symbol,
            partial(
                self._rest_trailing_stop, symbol, distance_ratio, None, client_order_id
            ),
        )

    async def update_position_stop_loss(
        self,
        symbol: Symbol,
        trigger_price: float,
        trigger_type: TriggerType = TriggerType.DEFAULT,
        client_order_id: str | None = None,
    ) -> PlacedOrder:
        """Leaves one stop-loss that closes the whole position.

        The stop-loss takes the new trigger price and trigger type, and a
        position holding none is given one, as every venue does.

        Args:
            client_order_id: Not carried; the simulator sets no client order id
                on the order it updates.

        Raises:
            NoOpenPositionError: If no open position exists for `symbol`.
        """
        self._get_open_position(symbol)
        guard = self.simulation_engine.update_position_guard(
            symbol, StopLossOrder, trigger_price, trigger_type
        ) or self.simulation_engine.rest_position_stop_loss(
            symbol, trigger_price, trigger_type
        )
        return PlacedOrder(order_id=guard.order_id)

    async def update_position_take_profit(
        self,
        symbol: Symbol,
        trigger_price: float,
        trigger_type: TriggerType = TriggerType.DEFAULT,
        client_order_id: str | None = None,
    ) -> PlacedOrder:
        """Leaves one take-profit that closes the whole position.

        The take-profit takes the new trigger price and trigger type.

        Args:
            client_order_id: Not carried; the simulator sets no client order id
                on the order it updates.

        Raises:
            NoOpenPositionError: If no open position exists for `symbol`.
            ExchangeRecoverableError: If no active take-profit order is attached.
        """
        return self._update_guard(
            symbol, TakeProfitOrder, trigger_price, trigger_type, "take-profit"
        )

    async def _conversion_rates(
        self, request: AccountStateRequest
    ) -> dict[Symbol, float]:
        if not request.balances:
            return {}
        return {
            symbol: await self.get_quote_conversion_rate(symbol)
            for symbol in request.cross_quoted
        }

    def _get_open_position(self, symbol: Symbol) -> PositionSnapshot:
        position = self.simulation_engine.open_positions.get(symbol)
        if position is None:
            raise NoOpenPositionError(f"No open position for symbol: {symbol}")
        return position

    def _require_one_step(self, quantity: float, symbol: Symbol) -> None:
        """A position of no steps has no entry price to average, and the count
        checked here is the one the fill counts, so no placed order can reach
        the engine with nothing to fill.

        Raises:
            ExchangeRecoverableError: If the quantity fills at no step.
        """
        if self.simulation_engine.order_steps(quantity) == 0:
            raise ExchangeRecoverableError(
                f"Order quantity {quantity} of {symbol} is under one quantity step"
            )

    async def _rest_trailing_stop(
        self,
        symbol: Symbol,
        trailing_share: float,
        quantity: float | None,
        client_order_id: str | None,
    ) -> PlacedOrder:
        if not is_trailing_share(trailing_share):
            raise BotCriticalError(
                f"{symbol}: the simulator holds a trailing stop at a share of the "
                f"price within (0, 1); received {trailing_share}"
            )
        trailing_stop = self.simulation_engine.rest_position_trailing_stop(
            symbol, trailing_share, quantity, client_order_id
        )
        return PlacedOrder(order_id=trailing_stop.order_id)

    def _update_guard(
        self,
        symbol: Symbol,
        guard_type: type[StopLossOrder] | type[TakeProfitOrder],
        trigger_price: float,
        trigger_type: TriggerType,
        guard_kind_name: str,
    ) -> PlacedOrder:
        self._get_open_position(symbol)
        guard = self.simulation_engine.update_position_guard(
            symbol, guard_type, trigger_price, trigger_type
        )
        if guard is None:
            raise ExchangeRecoverableError(
                f"No active {guard_kind_name} order found for position on {symbol}"
            )
        return PlacedOrder(order_id=guard.order_id)
