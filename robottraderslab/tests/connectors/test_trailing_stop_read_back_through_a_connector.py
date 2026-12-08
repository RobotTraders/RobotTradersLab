import importlib
import logging
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import pytest

from robottraderslab._internal.protection_readback import confirm_booked_protections
from robottraderslab_core import Symbol
from robottraderslab_core.engine import execute_trading_actions
from robottraderslab_core.futures import UpdatePositionTrailingStopAction

BTC_USD = Symbol("BTC", "USD", "USD")
LONG_ON_BTC = {
    "result": "success",
    "openPositions": [
        {
            "symbol": "PF_XBTUSD",
            "side": "long",
            "price": 81570.0,
            "fillTime": "2026-10-17T07:49:08.000Z",
            "size": 0.0001,
        }
    ],
}
TRAIL_ROW = {
    "symbol": "PF_XBTUSD",
    "side": "sell",
    "orderType": "trailing_stop",
    "stopPrice": 61572,
    "unfilledSize": 0.0001,
    "filledSize": 0,
    "status": "untouched",
    "reduceOnly": True,
    "triggerSignal": "mark",
    "trailingStopMaxDeviation": "2.00",
    "trailingStopDeviationUnit": "percent",
}
KRAKEN_INSTRUMENT = {
    "symbol": "PF_XBTUSD",
    "tradeable": True,
    "suspended": False,
    "postOnly": False,
    "tickSize": 0.5,
    "contractValueTradePrecision": 4,
    "marginLevels": [{"contracts": 0, "initialMargin": 0.02}],
}


@pytest.fixture
def kraken(pytestconfig: pytest.Config) -> ModuleType:
    """The Kraken connector; a missing plugin skips the case, or fails it under `--require-connectors`."""
    if pytestconfig.getoption("require_connectors", default=False):
        return importlib.import_module("robottraderslab_kraken.kraken_exchange")
    return pytest.importorskip("robottraderslab_kraken.kraken_exchange")


@pytest.fixture
async def lagging_venue(kraken: ModuleType) -> dict[str, Any]:
    """A Kraken account holding a long, whose open orders list a new trail late.

    A placement rests a trail under the order id `trail<n>` carrying the
    client order id sent, counted in `sends`, and the next `lag` open-orders
    reads leave it out; an id a listed trail carries is refused
    `clientOrderIdAlreadyExist`. `exchange` is the connector over it.
    """
    venue: dict[str, Any] = {"rows": [], "sends": 0, "lag": 0, "hidden": 0}
    client_module = importlib.import_module("robottraderslab_kraken.kraken_client")
    client = Mock(spec=client_module.KrakenClient)

    async def answer_get(endpoint, params=None):
        if endpoint == "/derivatives/api/v3/instruments":
            return {"result": "success", "instruments": [KRAKEN_INSTRUMENT]}
        if endpoint == "/derivatives/api/v3/leveragepreferences":
            return {"result": "success", "leveragePreferences": []}
        if endpoint == "/derivatives/api/v3/openpositions":
            return LONG_ON_BTC
        if endpoint == "/derivatives/api/v3/fills":
            return {"result": "success", "fills": []}
        listed = list(venue["rows"])
        if venue["hidden"]:
            venue["hidden"] -= 1
            listed = listed[:-1]
        return {"result": "success", "openOrders": listed}

    async def answer_post(endpoint, params):
        if endpoint == "/derivatives/api/v3/cancelorder":
            venue["rows"][:] = [
                row for row in venue["rows"] if row["order_id"] != params["order_id"]
            ]
            return {"result": "success", "cancelStatus": {"status": "cancelled"}}
        if params["cliOrdId"] in {row["cliOrdId"] for row in venue["rows"]}:
            return {
                "result": "success",
                "sendStatus": {"status": "clientOrderIdAlreadyExist", "order_id": "x"},
            }
        venue["sends"] += 1
        venue["hidden"] = venue["lag"]
        order_id = f"trail{venue['sends']}"
        venue["rows"].append(
            {**TRAIL_ROW, "order_id": order_id, "cliOrdId": params["cliOrdId"]}
        )
        return {
            "result": "success",
            "sendStatus": {"status": "placed", "order_id": order_id},
        }

    client.get.side_effect = answer_get
    client.post.side_effect = answer_post
    venue["exchange"] = kraken.KrakenExchange(client)
    await venue["exchange"].init()
    return venue


async def test_the_re_issue_of_a_trail_listed_late_returns_the_trail_resting(
    lagging_venue, caplog
):
    lagging_venue["lag"] = 2
    action = UpdatePositionTrailingStopAction(
        exchange=lagging_venue["exchange"],
        symbol=BTC_USD,
        distance_ratio=0.02,
        resting=(),
    )
    await execute_trading_actions([action], base_delay=0.0)

    with caplog.at_level(logging.WARNING):
        await confirm_booked_protections([action], base_delay=0.0)

    assert lagging_venue["sends"] == 1
    assert [row["order_id"] for row in lagging_venue["rows"]] == ["trail1"]
    assert "re-issuing it" in caplog.text
    assert "after being re-issued" not in caplog.text
