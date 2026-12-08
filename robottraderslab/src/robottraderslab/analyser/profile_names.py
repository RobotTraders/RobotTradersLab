from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import pandas as pd

from robottraderslab_core import Symbol
from robottraderslab_core.engine import profile_identity
from robottraderslab_core.strategies import profile_tag

_SYMBOL_KEY = "symbol"
_TIMEFRAME_KEY = "timeframe"
_TAG_KEY = "tag"
_PROFILE_NAME_COLUMN = "profile_name"


def name_profiles(
    trades: pd.DataFrame, profiles: Sequence[dict[str, Any]]
) -> pd.DataFrame:
    """A market traded by a single profile names every trade on it, whatever the
    orders were tagged with, so a strategy tagging its orders for its own
    purposes is still reported per profile.

    A market several profiles share is told apart by the tag alone, and a
    trade whose tag names none of them keeps no profile at all, since a
    report never states a fact nobody wrote.
    """
    if trades.empty or not profiles:
        return trades
    identities = identities_by_symbol(profiles)
    named = trades.copy()
    named[_PROFILE_NAME_COLUMN] = [
        identity_of(str(symbol), tag, identities)
        for symbol, tag in zip(named[_SYMBOL_KEY], named[_TAG_KEY])
    ]
    return named


def identities_by_symbol(
    profiles: Sequence[dict[str, Any]],
) -> dict[str, dict[str, str]]:
    """Return, for each symbol a profile trades, its profiles' names by tag.

    Args:
        profiles: The configurations the strategy ran, each holding a symbol
            and a timeframe, and a tag where several share a market.
    """
    identities: dict[str, dict[str, str]] = defaultdict(dict)
    for profile in profiles:
        symbol = str(Symbol.create(profile[_SYMBOL_KEY]))
        timeframe = profile[_TIMEFRAME_KEY]
        tag = profile.get(_TAG_KEY) or ""
        identities[symbol][profile_tag(timeframe, tag)] = profile_identity(
            symbol, timeframe, tag
        )
    return identities


def identity_of(
    symbol: str, tag: object, identities: dict[str, dict[str, str]]
) -> str | None:
    """Return the name of the profile an order of the symbol carrying the tag belongs to.

    A market one profile trades names that profile whatever the tag; a
    market several share names the profile the tag is the tag of, and none
    when the tag names none of them.

    Args:
        identities: The profiles' names by tag for each symbol, as
            `identities_by_symbol` returns them.
    """
    by_tag = identities.get(symbol)
    if by_tag is None:
        return None
    if len(by_tag) == 1:
        return next(iter(by_tag.values()))
    return by_tag.get(str(tag))
