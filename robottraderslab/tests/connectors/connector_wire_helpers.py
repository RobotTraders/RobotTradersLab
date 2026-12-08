import itertools
import json
from collections.abc import Awaitable, Callable
from typing import Any
from unittest.mock import Mock

from robottraderslab_bitget.bitget_account_type import AccountType
from robottraderslab_bitget.bitget_client import BitgetClient
from robottraderslab_bitget.bitget_exceptions import (
    BitgetHTTPError,
    BitgetServerError,
)
from robottraderslab_bitget.bitget_exchange import BitgetExchange
from robottraderslab_hyperliquid.hyperliquid_client import HyperliquidClient
from robottraderslab_hyperliquid.hyperliquid_exceptions import (
    HyperliquidConnectionError,
)
from robottraderslab_hyperliquid.hyperliquid_exchange import (
    HyperliquidFuturesExchange,
)
from robottraderslab_kraken.kraken_client import KrakenClient
from robottraderslab_kraken.kraken_exceptions import KrakenConnectionError
from robottraderslab_kraken.kraken_exchange import KrakenExchange
from wire_order_helpers import (
    BTC_USDT,
    ETH_USDT,
    HELD,
    SentOrder,
    WiredVenue,
    WireKind,
    WireLog,
)

from robottraderslab_core import Symbol
from robottraderslab_core.exchanges import HttpResponse, OrderSide

BITGET_SUCCESS = {"code": "00000", "msg": "success"}
CLASSIC_BATCH_ENDPOINT = "/api/v2/mix/order/batch-place-order"
CLASSIC_PLAN_ENDPOINT = "/api/v2/mix/order/place-plan-order"
UNIFIED_BATCH_ENDPOINT = "/api/v3/trade/place-batch"
UNIFIED_STRATEGY_ENDPOINT = "/api/v3/trade/place-strategy-order"
UNIFIED_ORDER_INFO_ENDPOINT = "/api/v3/trade/order-info"
BITGET_PLACEMENT_ENDPOINTS = frozenset(
    {
        CLASSIC_BATCH_ENDPOINT,
        "/api/v2/mix/order/place-order",
        CLASSIC_PLAN_ENDPOINT,
        UNIFIED_BATCH_ENDPOINT,
        "/api/v3/trade/place-order",
        UNIFIED_STRATEGY_ENDPOINT,
    }
)
KRAKEN_BATCH_ENDPOINT = "/derivatives/api/v3/batchorder"
KRAKEN_PLACEMENT_ENDPOINTS = frozenset(
    {"/derivatives/api/v3/sendorder", KRAKEN_BATCH_ENDPOINT}
)
KRAKEN_MARKET_TYPE = "mkt"
KRAKEN_TRIGGER_TYPES = frozenset({"stp", "take_profit", "trailing_stop"})
HYPERLIQUID_ACCOUNT = "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
HYPERLIQUID_COINS = ("BTC", "ETH")
HYPERLIQUID_MARKET_TIME_IN_FORCE = "Ioc"


async def bitget_classic_venue(wire: WireLog) -> WiredVenue:
    exchange = await BitgetExchange.create_from_client(
        _mocked_bitget_client(wire), account_type=AccountType.CLASSIC
    )
    return WiredVenue(exchange=exchange, symbols=(BTC_USDT, ETH_USDT), wire=wire)


async def bitget_unified_venue(wire: WireLog) -> WiredVenue:
    exchange = await BitgetExchange.create_from_client(_mocked_bitget_client(wire))
    return WiredVenue(exchange=exchange, symbols=(BTC_USDT, ETH_USDT), wire=wire)


async def kraken_venue(wire: WireLog) -> WiredVenue:
    exchange = KrakenExchange(_mocked_kraken_client(wire))
    await exchange.init()
    return WiredVenue(
        exchange=exchange,
        symbols=(Symbol("BTC", "USD", "USD"), Symbol("ETH", "USD", "USD")),
        wire=wire,
    )


async def hyperliquid_venue(wire: WireLog) -> WiredVenue:
    exchange = HyperliquidFuturesExchange(
        client=_mocked_hyperliquid_client(wire), account_address=HYPERLIQUID_ACCOUNT
    )
    await exchange.init()
    return WiredVenue(
        exchange=exchange,
        symbols=(Symbol.create("BTC/USDC:USDC"), Symbol.create("ETH/USDC:USDC")),
        wire=wire,
    )


VENUES: dict[str, Callable[[WireLog], Awaitable[WiredVenue]]] = {
    "bitget classic": bitget_classic_venue,
    "bitget unified": bitget_unified_venue,
    "kraken": kraken_venue,
    "hyperliquid": hyperliquid_venue,
}


def _mocked_bitget_client(wire: WireLog) -> Mock:
    """A Bitget client logging each placement request into the wire log.

    A unified `place-batch` holding a reduce-only element is refused whole,
    HTTP 400 with code `40932`, and none of its orders is placed or logged,
    as `raw/probes/2026-11-24_bitget-uta-batch-reduce-only.md` records.
    A unified `order-info` read by client order id finds no order, `25204`.
    """
    bitget_client = Mock(spec=BitgetClient)
    bitget_client.demo_trading = False
    reads = {
        "/api/v2/mix/market/contracts": _bitget_answer(
            [_classic_contract("BTC", "4"), _classic_contract("ETH", "2")]
        ),
        "/api/v2/mix/account/account": _bitget_answer(
            {
                "posMode": "one_way_mode",
                "assetMode": "single",
                "marginMode": "crossed",
                "crossedMarginLeverage": 20,
                "isolatedLongLever": 20,
                "isolatedShortLever": 20,
            }
        ),
        "/api/v3/market/instruments": _bitget_answer(
            [_unified_instrument("BTC", "4"), _unified_instrument("ETH", "2")]
        ),
        "/api/v3/account/settings": _bitget_answer(_unified_settings()),
        "/api/v3/position/current-position": _bitget_answer(
            {"list": [_unified_long("BTCUSDT"), _unified_long("ETHUSDT")]}
        ),
    }

    async def answer_get(endpoint: str, params: dict[str, str] | None = None) -> Any:
        if endpoint == UNIFIED_ORDER_INFO_ENDPOINT and "clientOid" in (params or {}):
            raise _bitget_no_such_order()
        return _modelled(reads, "GET", endpoint)

    async def answer_post(endpoint: str, params: Any) -> Any:
        if endpoint not in BITGET_PLACEMENT_ENDPOINTS:
            raise _unmodelled("POST", endpoint)
        if endpoint == UNIFIED_BATCH_ENDPOINT and any(
            element["reduceOnly"].lower() == "yes" for element in params
        ):
            raise _bitget_reduce_only_batch_refusal()
        sent = _bitget_sent(endpoint, params)
        await wire.carry(sent, _bitget_server_error())
        rows = [_bitget_placed(order.client_order_id) for order in sent]
        if endpoint == CLASSIC_BATCH_ENDPOINT:
            return _bitget_answer({"successList": rows, "failureList": []})
        if endpoint == UNIFIED_BATCH_ENDPOINT:
            return _bitget_answer(rows)
        return _bitget_answer(rows[0])

    bitget_client.get.side_effect = answer_get
    bitget_client.post.side_effect = answer_post
    return bitget_client


def _modelled(answers: dict[str, Any], method: str, path: str) -> Any:
    if path not in answers:
        raise _unmodelled(method, path)
    return answers[path]


def _unmodelled(method: str, path: str) -> AssertionError:
    return AssertionError(f"the mocked client models no {method} {path}")


def _bitget_answer(data: Any) -> dict[str, Any]:
    return {**BITGET_SUCCESS, "data": data}


def _bitget_sent(endpoint: str, params: Any) -> list[SentOrder]:
    if endpoint == CLASSIC_BATCH_ENDPOINT:
        return [
            _bitget_order(params["symbol"], element, triggered=False)
            for element in params["orderList"]
        ]
    if endpoint == UNIFIED_BATCH_ENDPOINT:
        return [
            _bitget_order(element["symbol"], element, triggered=False)
            for element in params
        ]
    triggered = endpoint in (CLASSIC_PLAN_ENDPOINT, UNIFIED_STRATEGY_ENDPOINT)
    return [_bitget_order(params["symbol"], params, triggered=triggered)]


def _bitget_order(
    symbol: str, element: dict[str, Any], *, triggered: bool
) -> SentOrder:
    return SentOrder(
        symbol=symbol,
        side=OrderSide(element["side"]),
        reduce_only=element["reduceOnly"].lower() == "yes",
        kind=_bitget_kind(element["orderType"], triggered=triggered),
        client_order_id=element["clientOid"],
    )


def _bitget_kind(order_type: str, *, triggered: bool) -> WireKind:
    if triggered:
        return WireKind.TRIGGER
    if order_type == "market":
        return WireKind.MARKET
    return WireKind.LIMIT


def _bitget_placed(client_order_id: str) -> dict[str, str]:
    return {"orderId": f"id-{client_order_id}", "clientOid": client_order_id}


def _bitget_reduce_only_batch_refusal() -> BitgetHTTPError:
    response = HttpResponse(
        status_code=400,
        reason_phrase="Bad Request",
        url="https://api.bitget.com/api/v3/trade/place-batch",
        path=UNIFIED_BATCH_ENDPOINT,
    )
    return BitgetHTTPError(
        response, code="40932", msg="reduceOnly orders are not allowed."
    )


def _bitget_no_such_order() -> BitgetHTTPError:
    response = HttpResponse(
        status_code=400,
        reason_phrase="Bad Request",
        url="https://api.bitget.com/api/v3/trade/order-info",
        path=UNIFIED_ORDER_INFO_ENDPOINT,
    )
    return BitgetHTTPError(response, code="25204", msg="Order does not exist")


def _bitget_server_error() -> BitgetServerError:
    response = HttpResponse(
        status_code=500,
        reason_phrase="Internal Server Error",
        url="https://api.bitget.com/test",
        path="/test",
    )
    return BitgetServerError(response, code="40015", msg="system error")


def _classic_contract(base: str, volume_place: str) -> dict[str, Any]:
    return {
        "symbol": f"{base}USDT",
        "baseCoin": base,
        "quoteCoin": "USDT",
        "buyLimitPriceRatio": "0.05",
        "sellLimitPriceRatio": "0.05",
        "feeRateUpRatio": "0.005",
        "makerFeeRate": "0.0002",
        "takerFeeRate": "0.0006",
        "openCostUpRatio": "0.01",
        "supportMarginCoins": ["USDT"],
        "minTradeNum": "0.01",
        "priceEndStep": "1",
        "volumePlace": volume_place,
        "pricePlace": "1",
        "sizeMultiplier": "0.01",
        "symbolType": "perpetual",
        "minTradeUSDT": "5",
        "maxSymbolOrderNum": "200",
        "maxProductOrderNum": "1000",
        "maxPositionNum": "150",
        "symbolStatus": "normal",
        "offTime": "-1",
        "limitOpenTime": "-1",
        "deliveryTime": "",
        "deliveryStartTime": "",
        "deliveryPeriod": "",
        "launchTime": "",
        "fundInterval": "8",
        "minLever": "1",
        "maxLever": "125",
        "posLimit": "0.1",
        "maintainTime": "",
        "openTime": "",
        "maxMarketOrderQty": "",
        "maxOrderQty": "",
    }


def _unified_instrument(base: str, quantity_precision: str) -> dict[str, Any]:
    return {
        "symbol": f"{base}USDT",
        "category": "USDT-FUTURES",
        "baseCoin": base,
        "quoteCoin": "USDT",
        "feeRateUpRatio": "0.005",
        "makerFeeRate": "0.0002",
        "takerFeeRate": "0.0006",
        "minOrderAmount": "5",
        "maxLeverage": "125",
        "openCostUpRatio": "0.01",
        "minOrderQty": "0.01",
        "maxOrderQty": "0",
        "maxMarketOrderQty": "",
        "pricePrecision": "1",
        "quantityPrecision": quantity_precision,
        "quotePrecision": "8",
        "priceMultiplier": "0.1",
        "quantityMultiplier": "0.01",
        "type": "perpetual",
        "status": "online",
    }


def _unified_settings() -> dict[str, Any]:
    return {
        "uid": "1111111111",
        "accountMode": "hybrid",
        "assetMode": "multi_assets",
        "accountLevel": "basic",
        "holdMode": "one_way_mode",
        "stpMode": "none",
        "deltaSwitch": "no",
        "repayMode": "manual",
        "symbolConfigList": [
            _unified_leverage("BTCUSDT"),
            _unified_leverage("ETHUSDT"),
        ],
        "coinConfigList": [],
    }


def _unified_leverage(symbol: str) -> dict[str, str]:
    return {
        "category": "USDT-FUTURES",
        "symbol": symbol,
        "marginMode": "crossed",
        "leverage": "1",
    }


def _unified_long(symbol: str) -> dict[str, str]:
    return {
        "category": "USDT-FUTURES",
        "symbol": symbol,
        "marginCoin": "USDT",
        "holdMode": "one_way_mode",
        "posSide": "long",
        "marginMode": "crossed",
        "positionBalance": "12.5",
        "available": str(HELD),
        "frozen": "0",
        "total": str(HELD),
        "leverage": "14",
        "curRealisedPnl": "0",
        "avgPrice": "99.0",
        "positionStatus": "normal",
        "unrealisedPnl": "0",
        "liquidationPrice": "77.0",
        "mmr": "0.004",
        "markPrice": "100.0",
        "createdTime": "1700000000000",
        "updatedTime": "1700000000000",
    }


def _mocked_kraken_client(wire: WireLog) -> Mock:
    kraken_client = Mock(spec=KrakenClient)
    reads = {
        "/derivatives/api/v3/instruments": {
            "result": "success",
            "instruments": [
                _kraken_instrument("PF_XBTUSD"),
                _kraken_instrument("PF_ETHUSD"),
            ],
        },
        "/derivatives/api/v3/leveragepreferences": {
            "result": "success",
            "leveragePreferences": [],
        },
        "/derivatives/api/v3/openorders": {"result": "success", "openOrders": []},
        "/derivatives/api/v3/fills": {"result": "success", "fills": []},
    }

    async def answer_get(endpoint: str, params: dict[str, Any] | None = None) -> Any:
        return _modelled(reads, "GET", endpoint)

    async def answer_post(endpoint: str, params: dict[str, Any]) -> Any:
        if endpoint not in KRAKEN_PLACEMENT_ENDPOINTS:
            raise _unmodelled("POST", endpoint)
        if endpoint == KRAKEN_BATCH_ENDPOINT:
            elements = json.loads(params["json"])["batchOrder"]
            await wire.carry(
                [_kraken_order(element) for element in elements],
                KrakenConnectionError("timeout"),
            )
            return {
                "result": "success",
                "batchStatus": [_kraken_batch_status(element) for element in elements],
            }
        await wire.carry([_kraken_order(params)], KrakenConnectionError("timeout"))
        return {
            "result": "success",
            "sendStatus": {"order_id": f"id-{params['cliOrdId']}", "status": "placed"},
        }

    kraken_client.get.side_effect = answer_get
    kraken_client.post.side_effect = answer_post
    return kraken_client


def _kraken_instrument(symbol: str) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "tradeable": True,
        "suspended": False,
        "postOnly": False,
        "tickSize": 0.5,
        "contractValueTradePrecision": 3,
        "marginLevels": [{"contracts": 0, "initialMargin": 0.02}],
    }


def _kraken_order(element: dict[str, Any]) -> SentOrder:
    return SentOrder(
        symbol=element["symbol"],
        side=OrderSide(element["side"]),
        reduce_only=str(element.get("reduceOnly", False)).lower() == "true",
        kind=_kraken_kind(element["orderType"]),
        client_order_id=element["cliOrdId"],
    )


def _kraken_kind(order_type: str) -> WireKind:
    if order_type in KRAKEN_TRIGGER_TYPES:
        return WireKind.TRIGGER
    if order_type == KRAKEN_MARKET_TYPE:
        return WireKind.MARKET
    return WireKind.LIMIT


def _kraken_batch_status(element: dict[str, Any]) -> dict[str, str]:
    return {
        "status": "placed",
        "order_tag": element["order_tag"],
        "order_id": f"id-{element['cliOrdId']}",
    }


def _mocked_hyperliquid_client(wire: WireLog) -> Mock:
    """A Hyperliquid client logging each `order` action into the wire log.

    Each order gets an oid of its own. An IOC order, the venue's market
    order, is answered `filled` with its size and a resting order
    `resting`, the status shapes the exchange endpoint page of Hyperliquid's
    API documentation gives and the plugin's own tests answer with
    (`plugins/robottraderslab-hyperliquid/tests/test_hyperliquid_exchange.py`,
    `_answering_bulks`, and `conftest.py`, `hyperliquid_client`).
    """
    hyperliquid_client = Mock(spec=HyperliquidClient)
    oids = itertools.count(1)
    reads: dict[str, Any] = {
        "meta": {
            "universe": [
                {"name": "BTC", "szDecimals": 5, "maxLeverage": 40},
                {"name": "ETH", "szDecimals": 4, "maxLeverage": 25},
            ]
        },
        "allMids": {"BTC": "40000.0", "ETH": "2000.0"},
        "orderStatus": {"status": "unknownOid"},
    }

    async def answer_info(payload: dict[str, Any]) -> Any:
        return _modelled(reads, "info", payload["type"])

    async def answer_exchange(action: dict[str, Any]) -> Any:
        if action["type"] != "order":
            raise _unmodelled("exchange", action["type"])
        orders = action["orders"]
        await wire.carry(
            [_hyperliquid_order(order) for order in orders],
            HyperliquidConnectionError("timeout"),
        )
        return {
            "status": "ok",
            "response": {
                "type": "order",
                "data": {
                    "statuses": [
                        _hyperliquid_status(order, next(oids)) for order in orders
                    ]
                },
            },
        }

    hyperliquid_client.info.side_effect = answer_info
    hyperliquid_client.exchange.side_effect = answer_exchange
    return hyperliquid_client


def _hyperliquid_order(order: dict[str, Any]) -> SentOrder:
    return SentOrder(
        symbol=HYPERLIQUID_COINS[order["a"]],
        side=OrderSide.BUY if order["b"] else OrderSide.SELL,
        reduce_only=order["r"],
        kind=_hyperliquid_kind(order["t"]),
        client_order_id=order["c"],
    )


def _hyperliquid_status(order: dict[str, Any], oid: int) -> dict[str, Any]:
    if _hyperliquid_kind(order["t"]) is WireKind.MARKET:
        return {"filled": {"oid": oid, "totalSz": order["s"], "avgPx": order["p"]}}
    return {"resting": {"oid": oid}}


def _hyperliquid_kind(order_type: dict[str, Any]) -> WireKind:
    if "trigger" in order_type:
        return WireKind.TRIGGER
    if order_type["limit"]["tif"] == HYPERLIQUID_MARKET_TIME_IN_FORCE:
        return WireKind.MARKET
    return WireKind.LIMIT
