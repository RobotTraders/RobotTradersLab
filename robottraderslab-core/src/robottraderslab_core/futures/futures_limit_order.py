from dataclasses import dataclass
from typing import Any, ClassVar

from robottraderslab_core._internal import (
    NO_VENUE_PARAMS,
    ActionResult,
    BaseExchangeAction,
    OnFillRead,
    OrderOutcome,
    OrderPlacement,
    OrderSide,
    OrderType,
    StopLoss,
    Symbol,
    TakeProfit,
    TimeInForce,
    TriggerType,
    VenueParams,
)
from robottraderslab_core.exceptions import ExchangeRecoverableError

from .futures_exchange_protocol import FuturesExchangeProtocol
from .futures_order_exposure import order_closes_exposure, order_opens_exposure


@dataclass(kw_only=True, slots=True)
class FuturesLimitOrderAction(BaseExchangeAction):
    """Rests on the book, filling only at the given price or better, placed
    once the trigger price is reached when one is set.

    Attributes:
        denial: Why the venue's trading rules refuse the order, None for one
            they accept.
    """

    kind: ClassVar[OrderType] = OrderType.LIMIT

    exchange: FuturesExchangeProtocol
    symbol: Symbol
    side: OrderSide
    price: float
    quantity: float
    reduce_only: bool = False
    stop_loss: StopLoss | None = None
    take_profit: TakeProfit | None = None
    trigger_price: float | None = None
    trigger_type: TriggerType = TriggerType.DEFAULT
    time_in_force: TimeInForce = TimeInForce.GTC
    reason: str | None = None
    extra_fields: dict[str, Any] | None = None
    params: VenueParams = NO_VENUE_PARAMS
    on_filled: OnFillRead | None = None
    denial: str | None = None

    @property
    def closes_exposure(self) -> bool:
        """Whether the order is booked as an exit or is reduce-only."""
        return order_closes_exposure(is_exit=self.is_exit, reduce_only=self.reduce_only)

    @property
    def is_entry(self) -> bool:
        """Whether the order opens or grows exposure and is no exit."""
        return order_opens_exposure(is_exit=self.is_exit, reduce_only=self.reduce_only)

    async def execute(self) -> ActionResult:
        if self.denial is not None:
            raise ExchangeRecoverableError(self.denial)
        placed_order = await self.exchange.place_limit_order(
            symbol=self.symbol,
            side=self.side,
            quantity=self.quantity,
            price=self.price,
            reduce_only=self.reduce_only,
            stop_loss=self.stop_loss,
            take_profit=self.take_profit,
            trigger_price=self.trigger_price,
            trigger_type=self.trigger_type,
            client_order_id=self.client_order_id,
            time_in_force=self.time_in_force,
            reason=self.reason,
            extra_fields=self.extra_fields,
            params=self.params,
        )

        return ActionResult(
            orders=(
                OrderOutcome(
                    placed_order=placed_order,
                    on_filled=self.on_filled,
                    placement=OrderPlacement(
                        order_id=placed_order.order_id,
                        symbol=self.symbol,
                        side=self.side,
                        quantity=self.quantity,
                        kind=self.kind,
                        price=self.price,
                        trigger_price=self.trigger_price,
                        client_order_id=self.client_order_id,
                        reason=self.reason,
                    ),
                ),
            )
        )
