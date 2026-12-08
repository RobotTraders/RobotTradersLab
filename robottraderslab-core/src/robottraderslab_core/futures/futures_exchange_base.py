from collections.abc import Sequence

from robottraderslab_core._internal import OrderModifyRequest, OrderRequest, PlacedOrder

from .futures_batching import modify_overlapped, place_reduce_only_market_first
from .futures_exchange_protocol import FuturesExchangeProtocol


class FuturesExchangeBase(FuturesExchangeProtocol):
    """Batch fallbacks for venues without batch endpoints.

    Each batch travels as one request per order. A venue with a
    batch endpoint overrides these so the batch travels as fewer requests.
    """

    async def modify_orders(
        self, requests: Sequence[OrderModifyRequest]
    ) -> list[PlacedOrder | None]:
        """Cancel and re-place one order per request, overlapping the requests."""
        return await modify_overlapped(self, requests)

    async def place_orders(
        self, requests: Sequence[OrderRequest]
    ) -> list[PlacedOrder | None]:
        """Place one order per request, the reduce-only market ones first and the others once those are answered.

        A reduce-only market order whose send fails in a way the caller
        retries, or that finds the venue unusable or the bot broken, leaves
        the other orders unsent.
        """
        return await place_reduce_only_market_first(self, requests)
