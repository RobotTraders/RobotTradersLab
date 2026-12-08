from collections import Counter
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any
from unittest.mock import Mock

import pytest

from robottraderslab import Symbol
from robottraderslab.exchanges import PositionSide, PositionSnapshot
from robottraderslab.futures import FuturesAccount
from robottraderslab.planner import plan_sends
from robottraderslab.strategies import (
    AccountSnapshot,
    AccountSnapshots,
    BookKeeper,
    StrategyRequirements,
)
from robottraderslab_core.engine import execute_trading_actions

BitgetClient = pytest.importorskip("robottraderslab_bitget.bitget_client").BitgetClient
BitgetExchange = pytest.importorskip(
    "robottraderslab_bitget.bitget_exchange"
).BitgetExchange

BTC_USDT = Symbol.create("BTC/USDT:USDT")
INSTRUMENTS_ENDPOINT = "/api/v3/market/instruments"
SETTINGS_ENDPOINT = "/api/v3/account/settings"
ORDER_INFO_ENDPOINT = "/api/v3/trade/order-info"
POSITIONS_ENDPOINT = "/api/v3/position/current-position"
PLACE_ORDER_ENDPOINT = "/api/v3/trade/place-order"
PLACE_BATCH_ENDPOINT = "/api/v3/trade/place-batch"
HELD = 3.0
ENTRY = 1.0
EXIT_SHARE = 1.0

INSTRUMENTS_RESPONSE = {
    "code": "00000",
    "msg": "success",
    "data": [
        {
            "symbol": "BTCUSDT",
            "category": "USDT-FUTURES",
            "baseCoin": "BTC",
            "quoteCoin": "USDT",
            "feeRateUpRatio": "0.005",
            "makerFeeRate": "0.0002",
            "takerFeeRate": "0.0006",
            "minOrderAmount": "5",
            "maxLeverage": "125",
            "openCostUpRatio": "0.01",
            "minOrderQty": "0.0001",
            "maxOrderQty": "1234",
            "maxMarketOrderQty": "567",
            "pricePrecision": "1",
            "quantityPrecision": "4",
            "quotePrecision": "8",
            "priceMultiplier": "0.1",
            "quantityMultiplier": "0.0001",
            "type": "perpetual",
            "status": "online",
        },
    ],
}

SETTINGS_RESPONSE = {
    "code": "00000",
    "msg": "success",
    "data": {
        "uid": "1111111111",
        "accountMode": "hybrid",
        "assetMode": "multi_assets",
        "accountLevel": "basic",
        "holdMode": "one_way_mode",
        "stpMode": "none",
        "deltaSwitch": "no",
        "repayMode": "manual",
        "symbolConfigList": [
            {
                "category": "USDT-FUTURES",
                "symbol": "BTCUSDT",
                "marginMode": "crossed",
                "leverage": "1",
            }
        ],
        "coinConfigList": [],
    },
}


@pytest.fixture
def bitget_client() -> Mock:
    client = Mock(spec=BitgetClient)
    client.demo_trading = False

    async def answer_get(endpoint: str, params: dict[str, str] | None = None) -> Any:
        if endpoint == INSTRUMENTS_ENDPOINT:
            return INSTRUMENTS_RESPONSE
        if endpoint == SETTINGS_ENDPOINT:
            return SETTINGS_RESPONSE
        if endpoint == ORDER_INFO_ENDPOINT:
            return _filled_order(params["orderId"])
        if endpoint == POSITIONS_ENDPOINT:
            return {"code": "00000", "msg": "success", "data": {"list": [_held()]}}
        return {"code": "00000", "msg": "success", "data": {}}

    async def answer_post(endpoint: str, params: Any) -> Any:
        if endpoint == PLACE_BATCH_ENDPOINT:
            rows = [_placed(element["clientOid"]) for element in params]
            return {"code": "00000", "msg": "success", "data": rows}
        return {"code": "00000", "msg": "success", "data": _placed(params["clientOid"])}

    client.get.side_effect = answer_get
    client.post.side_effect = answer_post
    return client


@pytest.fixture
def make_account(bitget_client: Mock) -> Callable[[], Awaitable[FuturesAccount]]:
    async def make() -> FuturesAccount:
        futures_account = FuturesAccount(
            await BitgetExchange.create_from_client(bitget_client)
        )
        await futures_account._read_instruments([BTC_USDT])
        return futures_account

    return make


async def test_a_staying_exit_makes_the_requests_the_same_exit_sent_ahead_makes(
    make_account, bitget_client
):
    ahead = await _requests_of_a_cycle(
        await make_account(), bitget_client, after_the_entry=False
    )
    bitget_client.reset_mock()

    staying = await _requests_of_a_cycle(
        await make_account(), bitget_client, after_the_entry=True
    )

    assert staying == ahead
    assert staying[PLACE_ORDER_ENDPOINT] == 3
    assert staying[ORDER_INFO_ENDPOINT] == 3


async def _requests_of_a_cycle(
    account: FuturesAccount, bitget_client: Mock, *, after_the_entry: bool
) -> Counter[str]:
    requirements = StrategyRequirements()
    requirements.account.add(account, symbols=[BTC_USDT], positions=True)
    bookkeeper = BookKeeper()
    entry = bookkeeper.add(account.short_entry(BTC_USDT, ENTRY).tag("1d-b"))
    bookkeeper.add(
        account.place_orders(
            [
                account.long_exit(BTC_USDT, EXIT_SHARE, reduce_only=False).tag("1d-a"),
                account.long_exit(BTC_USDT, EXIT_SHARE, reduce_only=False).tag("1d-c"),
            ]
        ),
        after=entry if after_the_entry else (),
    )
    await plan_sends(requirements, _holding(account), bookkeeper)

    callbacks = await execute_trading_actions(
        bookkeeper.list_actions(), declared_waits=bookkeeper.declared_waits()
    )
    for callback in callbacks:
        await callback()

    return Counter(
        [call.args[0] for call in bitget_client.post.call_args_list]
        + [call.args[0] for call in bitget_client.get.call_args_list]
    )


def _holding(account: FuturesAccount) -> AccountSnapshots:
    return AccountSnapshots(
        {
            account.name: AccountSnapshot(
                account_name=account.name,
                positions={
                    BTC_USDT: PositionSnapshot(
                        symbol=BTC_USDT,
                        side=PositionSide.LONG,
                        quantity=HELD,
                        average_entry_price=100.0,
                        entry_time=datetime(2026, 1, 1, tzinfo=UTC),
                        leverage=1.0,
                        liquidation_price=1.0,
                        stop_loss_price=None,
                        take_profit_price=None,
                    )
                },
                open_orders=[],
                executions=[],
            )
        }
    )


def _held() -> dict[str, str]:
    return {
        "category": "USDT-FUTURES",
        "symbol": "BTCUSDT",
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


def _placed(client_order_id: str) -> dict[str, str]:
    return {"orderId": f"id-{client_order_id}", "clientOid": client_order_id}


def _filled_order(order_id: str) -> dict[str, Any]:
    return {
        "code": "00000",
        "msg": "success",
        "data": {
            "orderId": order_id,
            "clientOid": "",
            "category": "USDT-FUTURES",
            "symbol": "BTCUSDT",
            "price": "0",
            "qty": "1",
            "amount": "0",
            "cumExecQty": "1",
            "cumExecValue": "100",
            "avgPrice": "100",
            "orderType": "market",
            "side": "sell",
            "timeInForce": "gtc",
            "orderStatus": "filled",
            "delegateType": "normal",
            "posSide": "long",
            "tradeSide": "open",
            "holdMode": "one_way_mode",
            "marginMode": "crossed",
            "reduceOnly": "NO",
            "takeProfit": "",
            "stopLoss": "",
            "feeDetail": [],
            "createdTime": "1700000000000",
            "updatedTime": "1700000001000",
        },
    }
