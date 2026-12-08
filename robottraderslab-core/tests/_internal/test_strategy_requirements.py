from robottraderslab_core._internal.strategy_requirements import StrategyRequirements


def test_two_requirements_share_no_memory():
    first = StrategyRequirements()
    second = StrategyRequirements()

    first.memory["reentry"] = {"BTC/USDT:USDT": {"long": {"cleared": False}}}

    assert second.memory == {}
