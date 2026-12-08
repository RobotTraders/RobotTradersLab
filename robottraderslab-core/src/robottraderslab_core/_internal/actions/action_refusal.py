from ..exceptions import ExchangeRecoverableError
from ..refusals import report_refusal
from .members import BaseExchangeAction


def report_action_refusal(
    action: BaseExchangeAction, error: ExchangeRecoverableError, what: str
) -> None:
    """Report a refusal of an action at the level it owes.

    The refusal is the venue's answer, or the denial the trading rules gave the
    action before it was sent. The action is reported as a refused exit when it
    closes exposure, whether it is booked as an exit or is reduce-only, and as
    `report_refusal` words the rest.

    Args:
        action: The action refused.
        error: The venue's answer, or the denial of the trading rules.
        what: How the action is named in the line.
    """
    report_refusal(
        action.symbol,
        action.tag,
        error,
        is_exit=action.closes_exposure,
        what=what,
    )
