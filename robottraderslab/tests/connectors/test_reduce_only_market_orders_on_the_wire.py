import importlib
from collections.abc import Awaitable, Callable

import pytest
from wire_order_helpers import (
    ENGINE_SIDE_VENUES,
    SCENARIOS,
    HandedBatches,
    Scenario,
    WiredVenue,
    WireLog,
    assert_reduce_only_market_orders_first,
    failed_client_order_ids,
    failed_request_count,
    leads_with_a_market_exit,
    placed_client_order_ids,
    send_booked,
    symbols_exited_at_market,
)

from robottraderslab.futures import FuturesAccount

IMPLEMENTATIONS = [
    "core fallback",
    "simulator",
    "bitget classic",
    "bitget unified",
    "kraken",
    "hyperliquid",
]
CONNECTOR_PLUGINS = (
    "robottraderslab_bitget",
    "robottraderslab_kraken",
    "robottraderslab_hyperliquid",
)


@pytest.fixture
async def venue(
    implementation: str, scenario: Scenario, pytestconfig: pytest.Config
) -> WiredVenue:
    """A connector case skips on a missing connector plugin, or fails under `--require-connectors`.

    Either names the plugin. The engine's CI job tests the engine exported without them; the
    workspace job runs this folder with the option.
    """
    wire = WireLog(fail_first_exit=scenario.failed_requests > 0)
    required = pytestconfig.getoption("require_connectors", default=False)
    build = (
        ENGINE_SIDE_VENUES.get(implementation)
        or _connector_venues(required=required)[implementation]
    )
    return await build(wire)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda scenario: scenario.name)
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
async def test_a_mixed_batch_reaches_the_wire_with_its_reduce_only_market_orders_first(
    venue, scenario
):
    traded = venue.symbols[: scenario.symbol_count]
    handed = HandedBatches(venue.exchange)
    account = FuturesAccount(handed)

    await send_booked(
        account, traded, scenario.orders(account, traded), planned=scenario.planned
    )

    wire = venue.wire.orders()
    placed = placed_client_order_ids(wire)
    assert_reduce_only_market_orders_first(wire)
    assert leads_with_a_market_exit(handed.batches[0]) is scenario.handed_exit_first
    assert len(symbols_exited_at_market(wire)) == scenario.symbol_count
    assert failed_request_count(wire) == scenario.failed_requests
    assert len(set(placed)) == scenario.order_count
    assert len(placed) == scenario.order_count
    assert failed_client_order_ids(wire) <= set(placed)


def _connector_venues(
    *, required: bool
) -> dict[str, Callable[[WireLog], Awaitable[WiredVenue]]]:
    for plugin in CONNECTOR_PLUGINS:
        _import_connector(plugin, required=required)
    venues: dict[str, Callable[[WireLog], Awaitable[WiredVenue]]] = (
        importlib.import_module("connector_wire_helpers").VENUES
    )
    return venues


def _import_connector(plugin: str, *, required: bool) -> None:
    reason = f"the connector plugin {plugin} is not installed"
    if not required:
        pytest.importorskip(plugin, reason=f"{reason}; install it to run this case")
        return
    try:
        importlib.import_module(plugin)
    except ImportError as error:
        raise pytest.fail.Exception(
            f"{reason}, and --require-connectors asks for it: {error}"
        ) from error
