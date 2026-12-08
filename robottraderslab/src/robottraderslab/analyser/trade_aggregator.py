import logging
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, replace
from itertools import chain
from typing import Any, cast

import pandas as pd

from robottraderslab_core.engine import (
    StepCount,
    passes_through_flat,
    to_quantity,
    to_step_count,
    untagged_fill_owner,
)
from robottraderslab_core.exchanges import OrderType

from .accounting_methods import (
    AccountingMethodChoice,
    get_accounting_method,
)
from .analysis_inputs import TRADE_COLUMNS
from .profile_names import identities_by_symbol, identity_of
from .trade_record import MatchedAmounts, TradeRecord

logger = logging.getLogger(__name__)

type _BookKey = tuple[str, str | None]

_BUY_FILL_TYPES = frozenset(
    {
        "enter_long",
        "add_to_long",
        "exit_short",
        "reduce_short",
        "liquidate_short",
        "spot_buy",
    }
)
_SPOT_SELL = "spot_sell"
_LONG = "long"
_SHORT = "short"


class TradeAggregator:
    """Each profile's fills are matched among themselves.

    A fill is read as its order's direction: one along the profile's
    position, or from flat, opens an entry, and an opposite one closes the
    profile's open entries in the order the accounting method picks, its
    excess opening the other side. A fill of no quantity is skipped. A spot
    sale opens nothing: what it finds no holding for is logged and left out
    of the trades and of the symbol's net position. A market one profile
    trades holds every fill on it. On a market several share, a stop-loss
    or take-profit carrying no profile's tag belongs to the profile whose
    position it closes, a fill no profile owns that ends the net position
    closes every position on the symbol, and any other fill no profile owns
    is matched apart under no profile. The fills of one order are joined
    into one; a close booked as two orders, a reducing part and a
    remainder, is two closing orders, so two trades whose results sum to
    the one close's.
    """

    def __init__(
        self,
        fills_df: pd.DataFrame,
        profiles: Sequence[dict[str, Any]],
        accounting_method: AccountingMethodChoice = AccountingMethodChoice.FIFO,
    ) -> None:
        """Validate the fills and hold them with the profiles they are matched for.

        Args:
            fills_df: One row per fill, indexed by its timestamp, with symbol,
                side, gross_quantity, net_quantity, price, fee, fill_type,
                order_id and order_kind columns. Quantities are in base
                currency and fee in quote currency; net_quantity is the
                actual position size once fees have shaved gross_quantity
                down. fill_type names the action, e.g. "enter_long" or
                "exit_long"; the fills of one order share its order_id.
            profiles: The configurations the strategy ran, each holding a
                symbol and a timeframe, and a tag where several share a
                market.

        Raises:
            ValueError: If the fills lack one of the columns named above, or
                the accounting method has no implementation.
        """
        _validate_fills_df(fills_df)
        self._fills = fills_df.copy()
        self._identities = identities_by_symbol(profiles)
        self._accounting_method = get_accounting_method(accounting_method)

        self._books: defaultdict[_BookKey, list[TradeRecord]] = defaultdict(list)
        self._net_steps: defaultdict[str, StepCount] = defaultdict(int)
        self._completed_trades: list[TradeRecord] = []

    @property
    def open_trades(self) -> pd.DataFrame:
        """The entries still open, each profile's apart from the others'."""
        return pd.DataFrame(
            [asdict(trade) for trade in chain.from_iterable(self._books.values())],
            columns=TRADE_COLUMNS,
        )

    @property
    def trades(self) -> pd.DataFrame:
        """The closed trades, newest entry first."""
        trades_df = pd.DataFrame(
            [asdict(trade) for trade in self._completed_trades],
            columns=TRADE_COLUMNS,
        )
        if not trades_df.empty:
            trades_df = trades_df.sort_values("entry_time", ascending=False)
        return trades_df

    def aggregate_trades(self) -> None:
        """Match every fill, in time order, into the trades and the open entries."""
        sorted_fills = self._fills.sort_index(kind="stable").reset_index(
            names="timestamp"
        )
        records = cast(list[dict[str, Any]], sorted_fills.to_dict("records"))
        for order_fill in _joined_by_order(records):
            self._apply(order_fill)

    def _apply(self, fill: dict[str, Any]) -> None:
        symbol = fill["symbol"]
        signed_steps = _signed_steps(fill)
        if signed_steps == 0:
            return
        before = self._net_steps[symbol]
        self._net_steps[symbol] = before + signed_steps
        tag = _present(fill.get("tag"))
        owner = identity_of(symbol, tag, self._identities)
        if owner is None and len(self._identities.get(symbol, ())) > 1:
            owner = untagged_fill_owner(
                self._held_on(symbol),
                before,
                signed_steps,
                _order_kind(fill["order_kind"]),
                tag,
            )
            if owner is None:
                self._apply_unowned(fill, before, signed_steps)
                return
        self._book(fill, (symbol, owner), signed_steps)

    def _apply_unowned(
        self, fill: dict[str, Any], before: StepCount, signed_steps: StepCount
    ) -> None:
        """Book a fill no profile owns under no profile.

        One that ends the net position first closes every position held on
        the symbol at its price, as the venue does, and only what it leaves
        beyond flat is held under no profile.
        """
        symbol = fill["symbol"]
        after = before + signed_steps
        if passes_through_flat(before, after):
            closing = [(key, self._held(key)) for key in self._books_on(symbol)]
            total = sum(abs(held) for _, held in closing) + abs(after)
            for key, held in closing:
                self._book(_closing_part(fill, abs(held), total), key, -held)
            if after == 0:
                return
            fill, signed_steps = _opening_part(fill, abs(after), total), after
        key = (symbol, None)
        if fill["fill_type"] != _SPOT_SELL or self._books[key]:
            _log_unowned(fill, signed_steps)
        self._book(fill, key, signed_steps)

    def _book(
        self, fill: dict[str, Any], key: _BookKey, signed_steps: StepCount
    ) -> None:
        entries = self._books[key]
        side = _LONG if signed_steps > 0 else _SHORT
        if entries and entries[0].side != side:
            completed, entries, left_steps = self._match_exit(entries, fill)
            self._completed_trades.extend(completed)
            self._books[key] = entries
            if left_steps == 0:
                return
            fill = _opening_part(fill, left_steps, to_step_count(fill["net_quantity"]))
        if fill["fill_type"] == _SPOT_SELL:
            self._net_steps[key[0]] += to_step_count(fill["net_quantity"])
            _log_unmatched(fill)
            return
        self._books[key] = self._accounting_method.handle_entry(
            entries, TradeRecord.from_entry(fill, side)
        )

    def _books_on(self, symbol: str) -> list[_BookKey]:
        return [
            key for key, entries in self._books.items() if key[0] == symbol and entries
        ]

    def _held(self, key: _BookKey) -> StepCount:
        entries = self._books[key]
        steps = sum(to_step_count(entry.net_quantity) for entry in entries)
        return steps if entries and entries[0].side == _LONG else -steps

    def _held_on(self, symbol: str) -> Iterator[tuple[str, StepCount]]:
        return (
            (identity, self._held((symbol, identity)))
            for identity in self._identities[symbol].values()
        )

    def _match_exit(
        self, entries: list[TradeRecord], fill: Mapping[str, Any]
    ) -> tuple[list[TradeRecord], list[TradeRecord], StepCount]:
        """Close the open entries an opposite fill covers, in the method's order.

        Every quantity that entered leaves in exactly one trade, and the entries
        still open keep their fill order so an accounting method reads the same
        history at every exit. No fill is finer than the quantity step an exit counts its entries down
        in, so an exit its open entries cover leaves nothing behind.

        Returns:
            The trades the exit closed, the entries still open after it, and
            the steps of the exit its entries did not cover.
        """
        exit_steps = to_step_count(fill["net_quantity"])
        remaining_steps = exit_steps
        completed: list[TradeRecord] = []
        consumed: set[int] = set()

        for entry in self._accounting_method.order_trades_for_exit(list(entries)):
            if remaining_steps == 0:
                break

            entry_steps = to_step_count(entry.net_quantity)
            matched_steps = min(entry_steps, remaining_steps)
            remaining_steps -= matched_steps
            matched = _matched_amounts(
                entry, entry_steps, fill, exit_steps, matched_steps
            )

            if matched_steps < entry_steps:
                closed = replace(entry)
                _reduce_entry(entry, matched)
            else:
                closed = entry
                consumed.add(id(entry))
            closed.fill_exit(fill, matched)
            completed.append(closed)

        remaining = [entry for entry in entries if id(entry) not in consumed]
        return completed, remaining, remaining_steps


def create_trade_aggregation(
    fills_df: pd.DataFrame,
    profiles: Sequence[dict[str, Any]],
    accounting_method: AccountingMethodChoice = AccountingMethodChoice.FIFO,
) -> "TradeAggregator":
    """Match the fills into trades, each profile's fills among themselves.

    Args:
        fills_df: The fills, as `TradeAggregator` takes them.
        profiles: The configurations the strategy ran, each holding a symbol
            and a timeframe, and a tag where several share a market; none
            when the strategy declares no profile.
        accounting_method: Which of a profile's open entries an opposite
            fill closes first.

    Raises:
        ValueError: If the fills lack a column `TradeAggregator` requires,
            or the accounting method has no implementation.
    """
    aggregator = TradeAggregator(fills_df, profiles, accounting_method)
    aggregator.aggregate_trades()
    return aggregator


def _joined_by_order(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Join the fills of one order into one fill, at the place of its first.

    A crossing order fills once for the position it closes and once for the
    one it opens, so its fills summed are what the order traded. A fill with
    no order behind it stands alone.
    """
    joined: list[dict[str, Any]] = []
    first_of_order: dict[str, dict[str, Any]] = {}
    for record in records:
        order_id = _present(record.get("order_id"))
        first = first_of_order.get(order_id) if order_id is not None else None
        if first is None:
            joined.append(record)
            if order_id is not None:
                first_of_order[order_id] = record
            continue
        first["net_quantity"] += record["net_quantity"]
        first["gross_quantity"] += record["gross_quantity"]
        first["fee"] += record["fee"]
    return joined


def _signed_steps(fill: Mapping[str, Any]) -> StepCount:
    steps = to_step_count(fill["net_quantity"])
    return steps if fill["fill_type"] in _BUY_FILL_TYPES else -steps


def _order_kind(value: object) -> OrderType | None:
    return OrderType(value) if isinstance(value, str) else None


def _present(value: object) -> str | None:
    """A column with no value reads as NaN once a frame holds it."""
    return value if isinstance(value, str) else None


def _closing_part(
    fill: dict[str, Any], steps: StepCount, of_steps: StepCount
) -> dict[str, Any]:
    """Return the part of a fill closing `steps` of its `of_steps`, with that share of its fee."""
    quantity = to_quantity(steps)
    return fill | {
        "net_quantity": quantity,
        "gross_quantity": quantity,
        "fee": fill["fee"] * steps / of_steps,
    }


def _opening_part(
    fill: dict[str, Any], steps: StepCount, of_steps: StepCount
) -> dict[str, Any]:
    """Return the part of a fill opening `steps` of its `of_steps`, with that share of its fee.

    A fee model that shaves a fill shaves what it opens, so the part keeps
    the whole of what the fill's gross quantity holds beyond its net.
    """
    quantity = to_quantity(steps)
    return fill | {
        "net_quantity": quantity,
        "gross_quantity": quantity + fill["gross_quantity"] - fill["net_quantity"],
        "fee": fill["fee"] * steps / of_steps,
    }


def _matched_amounts(
    entry: TradeRecord,
    entry_steps: StepCount,
    fill: Mapping[str, Any],
    exit_steps: StepCount,
    matched_steps: StepCount,
) -> MatchedAmounts:
    entry_share = matched_steps / entry_steps
    exit_share = matched_steps / exit_steps
    return MatchedAmounts(
        net=entry.net_quantity * entry_share,
        gross=entry.gross_quantity * entry_share,
        entry_fee=entry.entry_fee * entry_share,
        exit_fee=fill["fee"] * exit_share,
    )


def _reduce_entry(entry: TradeRecord, matched: MatchedAmounts) -> None:
    entry.net_quantity -= matched.net
    entry.gross_quantity -= matched.gross
    entry.entry_fee -= matched.entry_fee


def _log_unowned(fill: Mapping[str, Any], signed_steps: StepCount) -> None:
    logger.warning(
        "%s: %+g at %s was traded by an order carrying no profile's tag and "
        "closing no profile's position; the trade table holds it under no profile",
        fill["symbol"],
        to_quantity(signed_steps),
        fill["timestamp"],
    )


def _log_unmatched(fill: Mapping[str, Any]) -> None:
    logger.warning(
        "%s: a spot sale of %s at %s found no holding to close; "
        "the trade table leaves it out",
        fill["symbol"],
        fill["net_quantity"],
        fill["timestamp"],
    )


def _validate_fills_df(fills_df: pd.DataFrame) -> None:
    required_columns = {
        "symbol",
        "side",
        "gross_quantity",
        "net_quantity",
        "price",
        "fee",
        "fill_type",
        "order_id",
        "order_kind",
    }
    missing_columns = required_columns - set(fills_df.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required columns in fills dataframe: {missing_columns}"
        )
