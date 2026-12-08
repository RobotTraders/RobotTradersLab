from datetime import UTC, datetime, timedelta

from robottraderslab_core.engine import (
    BASE_DELAY_SECONDS,
    MAX_ATTEMPTS,
    AccountProtocol,
)
from robottraderslab_core.strategies import AccountSnapshots, StrategyRequirements

ATTRIBUTION_REACH = timedelta(days=90)


async def widen_tracked_positions(
    requirements: StrategyRequirements,
    account_snapshots: AccountSnapshots,
    *,
    executions_since: datetime,
    max_attempts: int = MAX_ATTEMPTS,
    base_delay: float = BASE_DELAY_SECONDS,
) -> None:
    """A tracker accounts for a symbol's whole position only from a moment
    the symbol held nothing, and the candle's own read reaches back no
    further than the strategy's lookback, so a position older than that
    leaves the tracker asking for more. No read widens for a symbol the venue's
    listing lacks: one the account shows no position on is settled, and one it
    still shows a position on is left as it stands.

    Args:
        account_snapshots: The snapshots of the cycle, holding the state of every
            account a tracker asks on.
        executions_since: Where the candle's own read starts. The second
            read never starts later, so a strategy whose lookback already
            reaches past the attribution span keeps every fill it had.
        max_attempts: Total retry attempts for transient errors, per read.
        base_delay: Base retry delay in seconds (doubled on each retry).
    """
    asking = requirements.tracker._unanchored()
    accounts = _accounts_by_name(requirements)
    since = attribution_read_start(executions_since)
    for requirement, symbols in asking:
        account = accounts[requirement.account.name]
        account_snapshot = account_snapshots.of(requirement.account)
        unlisted = await account._unlisted_among(symbols)
        for symbol in unlisted:
            if account_snapshot.position(symbol) is None:
                requirement.tracker.settle_unlisted(symbol)
        listed = symbols - unlisted
        if not listed:
            continue
        executions = await account._executions_since(
            since,
            listed,
            max_attempts=max_attempts,
            base_delay=base_delay,
        )
        requirement.tracker.widen(
            account_snapshot,
            executions,
            listed,
            since,
        )


def attribution_read_start(executions_since: datetime) -> datetime:
    """Return where the read widening an unanchored symbol starts.

    It reaches back ninety days from now, or to the candle's own read when
    that starts earlier, so no read of a cycle reaches a fill executed before
    it.

    Args:
        executions_since: Where the candle's own read starts; a moment naming
            no time zone is read as UTC, as the candles' own times are.
    """
    if executions_since.tzinfo is None:
        executions_since = executions_since.replace(tzinfo=UTC)
    return min(executions_since, datetime.now(UTC) - ATTRIBUTION_REACH)


def _accounts_by_name(
    requirements: StrategyRequirements,
) -> dict[str, AccountProtocol]:
    return {
        declared.account.name: declared.account
        for declared in requirements.account._get_all()
    }
