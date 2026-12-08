import logging
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from decimal import Decimal
from itertools import islice
from operator import attrgetter

from .account_snapshot import AccountSnapshot
from .actions.members import BRACKET_SUFFIXES, ProfileTag, tag_of
from .exceptions import BotCriticalError
from .order import Execution, OrderSide, OrderType
from .position import PositionSide, PositionSnapshot
from .position_tracker import TrackedPosition, TrackingId, position_steps
from .quantity import StepCount, to_quantity, to_step_count
from .symbol import Symbol

logger = logging.getLogger(__name__)

_PROTECTION_KINDS = frozenset({OrderType.STOP_LOSS, OrderType.TAKE_PROFIT})


@dataclass(slots=True)
class _SymbolCursor:
    latest_timestamp: datetime | None = None
    seen_at_latest: frozenset[str] = frozenset()
    net_steps: StepCount = 0
    external_steps: StepCount = 0
    external_opened_at: datetime | None = None
    unattributed_steps: StepCount = 0
    outside_fills: dict[str, datetime] = field(default_factory=dict)


type _FoldState = tuple[
    dict[TrackingId, StepCount],
    StepCount,
    StepCount,
    datetime | None,
    dict[str, datetime],
]


@dataclass(frozen=True, slots=True)
class ReportedOutside:
    """What was last reported of a symbol's quantity held outside the strategy.

    Attributes:
        steps: The quantity held outside last reported, signed, in whole steps.
        fills: The fills already reported as moving it, by execution id, with
            the moment each was executed.
        unattributed: Whether the last report found part of the venue's
            position explained by no fill its widened read held.
    """

    steps: StepCount = 0
    fills: Mapping[str, datetime] = field(default_factory=dict)
    unattributed: bool = False


_NOTHING_REPORTED = ReportedOutside()


class ExchangePositionTracker:
    """A tracking id's position, derived from the venue's own fills alone.

    A venue reports one netted position per symbol however many tracking ids
    share it, so each id's share is resolved from the tag its own orders
    carry. A stop firing between candles, a hand on the exchange, or a
    resumed process with no local state all leave it correct.
    """

    def __init__(
        self,
        ids_by_symbol: Mapping[Symbol, tuple[TrackingId, ...]],
        id_by_symbol_tag: Mapping[tuple[Symbol, str], TrackingId],
        netted: bool,
    ) -> None:
        """Build through `create`, which validates and inverts the tag map first.

        Args:
            id_by_symbol_tag: The tracking id a tag resolves to on a symbol.
            netted: Whether a fill taking a symbol's net through flat clears
                every id of that symbol.
        """
        self._ids_by_symbol = ids_by_symbol
        self._id_by_symbol_tag = id_by_symbol_tag
        self._netted = netted
        self._exposure: dict[TrackingId, StepCount] = {}
        self._cursors = {symbol: _SymbolCursor() for symbol in ids_by_symbol}
        self._unanchored: set[Symbol] = set()
        self._reported: dict[str, ReportedOutside] = {}
        self._widened: dict[Symbol, datetime] = {}

    @classmethod
    def create(
        cls,
        ids_by_symbol: Mapping[Symbol, tuple[TrackingId, ...]],
        tags: Mapping[TrackingId, ProfileTag],
        *,
        netted: bool = False,
    ) -> "ExchangePositionTracker":
        """Rejects a bad tag before any tracker built from it exists.

        Args:
            tags: The tag each declared id's own orders carry.
            netted: Whether the declared ids on a symbol are the legs of the
                symbol's one netted position, which ends when the venue's net
                reaches flat.

        Raises:
            BotCriticalError: If tags leave a declared id untagged, or
                one is shared by two tracking ids on one symbol.
        """
        _require_every_id_tagged(ids_by_symbol, tags)
        return cls(ids_by_symbol, _id_by_symbol_tag(ids_by_symbol, tags), netted)

    def get(self, tracking_id: TrackingId) -> TrackedPosition | None:
        """Return the exposure the venue's own fills have folded onto the id."""
        steps = self._exposure.get(tracking_id, 0)
        if steps == 0:
            return None
        side = PositionSide.LONG if steps > 0 else PositionSide.SHORT
        return TrackedPosition(side, to_quantity(abs(steps)))

    def refresh(self, account_snapshot: AccountSnapshot) -> bool:
        """Return whether a symbol is left the fold cannot account for.

        Runs once per candle, after the snapshot fetch and before any
        booking, so every tracked id reflects what the venue reports before
        a strategy acts on it. Work is proportional to what is new: an
        execution already folded is never folded again. A symbol is settled
        on every candle, since a delisting settlement or a fill landing after
        the read moves the venue's position with no new execution; its new
        executions are folded only when it has some.

        Args:
            account_snapshot: The account's state of the candle, which must
                declare the account's positions (`positions=True` on
                `requirements.account.add`).

        Returns:
            Whether a symbol is left the fold cannot account for, the
            question `unanchored_symbols` then answers in full.

        Raises:
            BotCriticalError: If `account_snapshot` declared no positions.
        """
        new_by_symbol = self._new_by_symbol(account_snapshot._account_executions())
        positions = account_snapshot._account_positions()
        cursors = self._cursors
        self._widened.clear()
        for symbol in self._ids_by_symbol:
            cursor = cursors[symbol]
            new_executions = new_by_symbol.get(symbol)
            if new_executions:
                self._walk(symbol, cursor, new_executions)
            self._settle(symbol, cursor, positions.get(symbol))
        return bool(self._unanchored)

    def report(self, forget_before: datetime) -> Mapping[str, ReportedOutside]:
        """Log what each symbol's quantity held outside the strategy did since the last report.

        Runs after `refresh`, and after `widen` when the refresh asked for it.
        A fill that moved the quantity is news when no earlier report holds
        its execution id, whenever the venue published it. Each symbol logs
        at most one line: an ERROR naming the command that closes the quantity
        when news leaves it standing at another quantity than last reported; a
        WARNING that it is gone when it now stands at nothing and news moved it
        or the last report held some, a symbol with no report yet saying
        nothing at nothing; an INFO while it stands otherwise. A symbol the fold cannot account
        for keeps what was last reported of it. One whose widened read still
        explains part of the venue's position by no fill is stated at INFO
        by the first report that finds it so, since the venue can publish a
        fill after the read, and is a WARNING naming how far back the fills
        were read from the next report that finds it so on. The report
        replaces what `restore_reported` handed, or what this tracker
        reported before.

        Args:
            forget_before: The start of the furthest read any later cycle
                makes; a fill executed before it is dropped from the report,
                since no later read holds it.

        Returns:
            What is reported of each declared symbol, by the symbol's name.
        """
        reported = self._reported
        for symbol in self._ids_by_symbol:
            cursor = self._cursors[symbol]
            last = reported.get(symbol)
            if symbol not in self._unanchored:
                reported[symbol] = _report_against(symbol, cursor, last, forget_before)
                cursor.outside_fills.clear()
                continue
            read_since = self._widened.get(symbol)
            if read_since is not None:
                reported[symbol] = _report_unattributed(
                    symbol,
                    cursor.unattributed_steps,
                    _NOTHING_REPORTED if last is None else last,
                    read_since,
                )
        return reported

    def restore_reported(self, stored: Mapping[str, ReportedOutside]) -> None:
        """Take what an earlier process last reported, the base of the next `report`.

        Args:
            stored: What was reported of each symbol, by the symbol's name; a
                symbol the tracker was not declared on is left out.
        """
        for symbol in self._ids_by_symbol:
            entry = stored.get(symbol)
            if entry is not None:
                self._reported[symbol] = entry

    def settle_unlisted(self, symbol: Symbol) -> None:
        """Settle a symbol the venue's listing lacks and the account holds no position on.

        A delisting settles every position on the contract and no fill of it
        arrives afterwards, so the profiles on the symbol hold nothing
        whatever fills the window carries. The venue's listing keeps the
        symbol settled, so it stays unanchored.

        Args:
            symbol: A symbol the tracker was declared on, which the account's
                position read shows no position on.

        Raises:
            KeyError: If the tracker was not declared on the symbol.
        """
        self._clear(symbol, self._cursors[symbol])
        logger.warning(
            f"{symbol}: the venue lists no contract for it, so its position is "
            "settled and no profile holds any of it"
        )

    def unanchored_symbols(self) -> frozenset[Symbol]:
        """Return the symbols whose fills do not reach back to a flat moment.

        The fold accounts for every unit of the venue's position only once it
        starts from a moment the symbol held nothing, so a symbol naming
        itself here is asking for a read reaching further back.
        """
        return frozenset(self._unanchored)

    def widen(
        self,
        account_snapshot: AccountSnapshot,
        executions: Sequence[Execution],
        symbols: Iterable[Symbol],
        read_since: datetime,
    ) -> None:
        """Fold the longer read of each unanchored symbol.

        A symbol whose read is widened is reported by `report` once it has
        been, since the wider fold is what decides how much of it has an
        owner.

        Args:
            account_snapshot: The account's state of the candle, which must
                declare the account's positions (`positions=True` on
                `requirements.account.add`).
            executions: The executions of the longer read, whatever symbol,
                from which each widened symbol takes its own.
            symbols: The unanchored symbols the venue still lists, each one the
                tracker was declared on.
            read_since: Where that read starts, which is what a position
                still unattributed after it was opened before.

        Raises:
            BotCriticalError: If `account_snapshot` declared no positions.
            KeyError: If the tracker was not declared on a symbol.
        """
        for symbol in symbols:
            self._refold(symbol, account_snapshot, executions)
            self._widened[symbol] = read_since

    def _attribute(
        self, symbol: Symbol, execution: Execution, before: StepCount, after: StepCount
    ) -> TrackingId | None:
        tracking_id = self._owner(symbol, execution)
        if tracking_id is not None:
            return tracking_id
        return untagged_fill_owner(
            self._held_on(symbol),
            before,
            after - before,
            execution.kind,
            tag_of(execution.client_order_id),
        )

    def _clear(self, symbol: Symbol, cursor: _SymbolCursor) -> None:
        self._drop_exposure(symbol)
        cursor.external_steps = 0
        cursor.external_opened_at = None

    def _drop_exposure(self, symbol: Symbol) -> None:
        for tracking_id in self._ids_by_symbol[symbol]:
            self._exposure.pop(tracking_id, None)

    def _fold(
        self,
        symbol: Symbol,
        cursor: _SymbolCursor,
        execution: Execution,
        signed_steps: StepCount,
    ) -> None:
        """Fold one fill into the exposure of the id that owns it.

        A tag names the declared id whose order produced the fill, so the
        fill moves that id's exposure alone, whatever the venue calls its
        effect: ids offsetting each other net the venue flat while each keeps
        its own side. A fill carrying no declared tag was placed outside these
        declarations, and what it opens is held outside them too.

        A close nets the whole symbol, so an untagged fill taking the venue
        through flat leaves nothing standing behind it, and what it leaves in
        front of it was opened outside these declarations like the fill
        itself. An untagged fill that neither finds nor leaves a quantity held
        outside, a liquidation closing only what the declared ids held, has
        nothing outside to report.

        A stop-loss or take-profit the venue fires carries no label of its
        own, so one taking the venue's position short of flat belongs to the
        id holding what it closes: the only one on the side it closes, or the
        one whose exposure it equals when several hold it. The pieces of one
        such order read together arrive here as one fill when one id alone
        owns their sum or, with no other fill between them, they take the
        venue through flat, and one by one otherwise. A protection no id alone owns, short of flat, closes the
        strategy's own position in part: when the ids on the side it closes
        hold at least the fill, each keeps its share of what the side holds
        after it, in proportion to what it held, and nothing is held outside.

        On a netted declaration the ids are the legs of one position, so a tagged
        fill taking the venue to flat or through it ends that position too: every
        id is cleared, and what a crossing fill leaves in front of flat is the
        opening of the next position, held by the fill's own id.

        Folding in whole steps, the unit a fill is never finer than, keeps
        two fills that cancel exactly from leaving any residue behind.
        """
        before = cursor.net_steps
        after = before + signed_steps
        cursor.net_steps = after
        tracking_id = self._attribute(symbol, execution, before, after)
        if tracking_id is None and self._share_protection(
            symbol, execution, before, signed_steps
        ):
            return
        held_outside = cursor.external_steps != 0
        if passes_through_flat(before, after) and (tracking_id is None or self._netted):
            self._restart_at_flat(symbol, cursor, tracking_id, after)
        elif tracking_id is not None:
            self._exposure[tracking_id] = (
                self._exposure.get(tracking_id, 0) + signed_steps
            )
            return
        else:
            cursor.external_steps += signed_steps
        self._report_outside_move(symbol, cursor, execution, held_outside)

    def _fold_runs(
        self,
        symbol: Symbol,
        cursor: _SymbolCursor,
        folded: Sequence[Execution],
        moved: frozenset[str],
    ) -> str | None:
        """Fold each run of `folded`, returning the first moved order no id owns whole.

        A moved order's joined pieces fold as one fill only when one id alone
        owns their sum; otherwise the fold stops there, since its pieces belong
        at their own places in the read.
        """
        for first, last, order_steps in _protection_orders(folded):
            execution = folded[last]
            if first == last:
                self._fold(symbol, cursor, execution, order_steps)
                continue
            if execution.order_id in moved and passes_through_flat(
                cursor.net_steps, cursor.net_steps + order_steps
            ):
                return execution.order_id
            if self._folded_whole(symbol, cursor, execution, order_steps):
                self._fold(symbol, cursor, execution, order_steps)
                continue
            if execution.order_id in moved:
                return execution.order_id
            for piece in islice(folded, first, last + 1):
                self._fold(symbol, cursor, piece, signed_steps(piece))
        return None

    def _folded_whole(
        self,
        symbol: Symbol,
        cursor: _SymbolCursor,
        execution: Execution,
        order_steps: StepCount,
    ) -> bool:
        """Return whether the pieces of one protection order are folded as one fill.

        Together they end the position when they take the venue through flat,
        and they close one id's position when that id alone owns their sum;
        otherwise each piece is attributed on its own, as it would be read
        alone.
        """
        before = cursor.net_steps
        after = before + order_steps
        return passes_through_flat(before, after) or (
            self._attribute(symbol, execution, before, after) is not None
        )

    def _held_on(self, symbol: Symbol) -> Iterator[tuple[TrackingId, StepCount]]:
        exposure = self._exposure
        return (
            (tracking_id, exposure.get(tracking_id, 0))
            for tracking_id in self._ids_by_symbol[symbol]
        )

    def _new_by_symbol(
        self, executions: Iterable[Execution]
    ) -> dict[Symbol, list[Execution]]:
        """Return each symbol's executions the fold has not yet seen.

        One pass over a read in any order, each execution weighed against
        its own symbol's cursor, since neither the venue's order nor a
        connector's concatenation of several reads says where the new ones
        are.

        Fills share exact timestamps, so the cursor also tracks the ids
        already folded at its latest timestamp.
        """
        found: dict[Symbol, list[Execution]] = {}
        cursors = self._cursors
        for execution in executions:
            cursor = cursors.get(execution.symbol)
            if cursor is None:
                continue
            boundary = cursor.latest_timestamp
            if boundary is not None:
                timestamp = execution.timestamp
                if timestamp < boundary or (
                    timestamp == boundary
                    and execution.execution_id in cursor.seen_at_latest
                ):
                    continue
            found.setdefault(execution.symbol, []).append(execution)
        return found

    def _owner(self, symbol: Symbol, execution: Execution) -> TrackingId | None:
        tag = tag_of(execution.client_order_id)
        if tag is None:
            return None
        return self._id_by_symbol_tag.get((symbol, tag))

    def _refold(
        self,
        symbol: Symbol,
        account_snapshot: AccountSnapshot,
        executions: Sequence[Execution],
    ) -> _SymbolCursor:
        cursor = _SymbolCursor()
        self._cursors[symbol] = cursor
        self._unanchored.discard(symbol)
        self._clear(symbol, cursor)
        self._walk(symbol, cursor, on_symbol(executions, symbol))
        self._settle(symbol, cursor, account_snapshot.position(symbol))
        return cursor

    def _report_outside_move(
        self,
        symbol: Symbol,
        cursor: _SymbolCursor,
        execution: Execution,
        held_outside: bool,
    ) -> None:
        if not held_outside and cursor.external_steps == 0:
            return
        cursor.outside_fills[execution.execution_id] = execution.timestamp
        if cursor.external_steps == 0:
            cursor.external_opened_at = None
        elif cursor.external_opened_at is None:
            cursor.external_opened_at = execution.timestamp

    def _restart_at_flat(
        self,
        symbol: Symbol,
        cursor: _SymbolCursor,
        owner: TrackingId | None,
        remainder: StepCount,
    ) -> None:
        self._clear(symbol, cursor)
        if owner is None:
            cursor.external_steps = remainder
        elif remainder != 0:
            self._exposure[owner] = remainder

    def _restore(
        self, symbol: Symbol, cursor: _SymbolCursor, state: _FoldState
    ) -> None:
        exposure, net_steps, external_steps, opened_at, outside_fills = state
        self._drop_exposure(symbol)
        self._exposure.update(exposure)
        cursor.net_steps = net_steps
        cursor.external_steps = external_steps
        cursor.external_opened_at = opened_at
        cursor.outside_fills = outside_fills

    def _settle(
        self, symbol: Symbol, cursor: _SymbolCursor, position: PositionSnapshot | None
    ) -> None:
        unattributed = position_steps(position) - cursor.net_steps
        if unattributed == cursor.unattributed_steps:
            return
        cursor.unattributed_steps = unattributed
        if unattributed == 0:
            self._unanchored.discard(symbol)
        else:
            self._unanchored.add(symbol)

    def _share_protection(
        self,
        symbol: Symbol,
        execution: Execution,
        before: StepCount,
        signed_steps: StepCount,
    ) -> bool:
        """Return whether a protection no id alone owns was shared among its side's ids.

        Only a protection short of flat leaves the position standing; ids
        holding less than the fill did not hold all it closed, so they share
        nothing.
        """
        if not is_unlabelled_protection(execution) or passes_through_flat(
            before, before + signed_steps
        ):
            return False
        shares = _protection_shares(self._held_on(symbol), signed_steps)
        if shares is None:
            return False
        self._exposure.update(shares)
        return True

    def _state_of(self, symbol: Symbol, cursor: _SymbolCursor) -> _FoldState:
        exposure = self._exposure
        return (
            {
                tracking_id: exposure[tracking_id]
                for tracking_id in self._ids_by_symbol[symbol]
                if tracking_id in exposure
            },
            cursor.net_steps,
            cursor.external_steps,
            cursor.external_opened_at,
            dict(cursor.outside_fills),
        )

    def _walk(
        self, symbol: Symbol, cursor: _SymbolCursor, new_executions: Sequence[Execution]
    ) -> None:
        """Fold a symbol's new executions in the venue's order.

        The pieces of a protection order that other executions separate are
        folded beside the order's last piece when one id alone owns their sum;
        otherwise the read is folded again from its start with each piece of
        that order at its own place.
        """
        if not new_executions:
            return
        folded = sorted(new_executions, key=attrgetter("venue_order"))
        apart: set[str] = set()
        while True:
            order, moved = _regrouped(folded, apart)
            before = self._state_of(symbol, cursor) if moved else None
            unjoined = self._fold_runs(symbol, cursor, order, moved)
            if before is None or unjoined is None:
                break
            self._restore(symbol, cursor, before)
            apart.add(unjoined)
        _advance_cursor(cursor, folded)


def is_unlabelled_protection(execution: Execution) -> bool:
    """Return whether the execution is a protection fill with no tag of its own.

    A protection of a bracket order names no tracking id either, so it counts
    as untagged.
    """
    return _is_unlabelled_protection(execution.kind, tag_of(execution.client_order_id))


def on_symbol(executions: Iterable[Execution], symbol: Symbol) -> list[Execution]:
    """Return the executions that fill the symbol."""
    return [execution for execution in executions if execution.symbol == symbol]


def passes_through_flat(before: StepCount, after: StepCount) -> bool:
    """Return whether a fill taking a net position from `before` to `after` ends it.

    A fill from flat ends nothing; one that reaches flat or crosses it ends
    the position it started from.

    Args:
        before: The signed net position before the fill, in whole steps.
        after: The signed net position after the fill, in whole steps.
    """
    if before == 0:
        return False
    return after == 0 or (before > 0) != (after > 0)


def signed_steps(execution: Execution) -> StepCount:
    """Return the execution's quantity in whole steps, negative on a sell."""
    steps = to_step_count(execution.quantity)
    return steps if execution.side == OrderSide.BUY else -steps


def untagged_fill_owner[T](
    held_by_id: Iterable[tuple[T, StepCount]],
    before: StepCount,
    signed_steps: StepCount,
    kind: OrderType | None,
    tag: str | None,
) -> T | None:
    """Return the id a fill no declared tag names belongs to, None when no id alone owns it.

    A stop-loss or take-profit the venue fires carries no label of its own,
    so one taking the net position short of flat belongs to the id holding
    what it closes: the only id on the side it closes, when that id holds at
    least what the fill closes, or the one id whose held steps equal what the
    fill closes when several hold that side. Any other such fill belongs to
    no id alone.

    Args:
        held_by_id: Each id declared on the fill's symbol, with the signed
            whole steps it holds before the fill.
        before: The symbol's signed net position before the fill, in whole
            steps.
        signed_steps: The fill's quantity in whole steps, negative on a sell.
        kind: The kind of the order behind the fill; None for a fill no order
            made, such as a liquidation.
        tag: The tag the fill's client order id carries, None when it carries
            none.
    """
    if not _is_unlabelled_protection(kind, tag) or passes_through_flat(
        before, before + signed_steps
    ):
        return None
    return _closed_id(held_by_id, signed_steps)


def _require_every_id_tagged(
    ids_by_symbol: Mapping[Symbol, tuple[TrackingId, ...]],
    tags: Mapping[TrackingId, ProfileTag],
) -> None:
    declared_ids = {
        tracking_id for ids in ids_by_symbol.values() for tracking_id in ids
    }
    missing = sorted(declared_ids - tags.keys())
    if missing:
        raise BotCriticalError(
            f"Tracking id(s) {missing} have no tag; give every id declared in "
            "requirements.tracker.add(tags=...) its own tag."
        )


def _id_by_symbol_tag(
    ids_by_symbol: Mapping[Symbol, tuple[TrackingId, ...]],
    tags: Mapping[TrackingId, ProfileTag],
) -> dict[tuple[Symbol, str], TrackingId]:
    """Invert the tag map to the id a tag resolves to on a symbol.

    A fill carries its symbol, so a tag only has to be unique among the
    ids declared on that symbol.
    """
    inverted: dict[tuple[Symbol, str], TrackingId] = {}
    for symbol, tracking_ids in ids_by_symbol.items():
        for tracking_id in tracking_ids:
            tag = tags[tracking_id]
            collision = inverted.get((symbol, tag))
            if collision is not None:
                raise BotCriticalError(
                    f"Tracking ids '{collision}' and '{tracking_id}' share the "
                    f"tag '{tag}' on {symbol}; give every tracking id on a "
                    "symbol its own tag."
                )
            inverted[(symbol, tag)] = tracking_id
    return inverted


def _report_against(
    symbol: Symbol,
    cursor: _SymbolCursor,
    reported: ReportedOutside | None,
    forget_before: datetime,
) -> ReportedOutside:
    """Log what the symbol's quantity held outside did against the last report, and return the new one.

    A symbol with no report yet, `reported` None, says nothing of a quantity
    standing at nothing, since no line said it was opened.
    """
    last = _NOTHING_REPORTED if reported is None else reported
    current = cursor.external_steps
    moved = cursor.outside_fills
    news = {
        execution_id: moment
        for execution_id, moment in moved.items()
        if execution_id not in last.fills
    }
    _log_report(symbol, cursor, reported, bool(news))
    if (
        reported is not None
        and not news
        and current == last.steps
        and not last.unattributed
        and all(moment >= forget_before for moment in last.fills.values())
    ):
        return last
    kept = {**last.fills, **news}
    return ReportedOutside(
        current,
        {
            execution_id: moment
            for execution_id, moment in kept.items()
            if moment >= forget_before
        },
    )


def _log_report(
    symbol: Symbol, cursor: _SymbolCursor, reported: ReportedOutside | None, news: bool
) -> None:
    """Log the one line a report of the quantity held outside owes, if any."""
    current = cursor.external_steps
    last_steps = 0 if reported is None else reported.steps
    if current == 0:
        if reported is not None and (news or last_steps != 0):
            _log_external(symbol, cursor)
    elif news and current != last_steps:
        _log_external(symbol, cursor)
    else:
        _log_standing_external(symbol, cursor)


def _report_unattributed(
    symbol: Symbol, steps: StepCount, last: ReportedOutside, read_since: datetime
) -> ReportedOutside:
    """Log the quantity no fill read explains, and return the report marking it."""
    if last.unattributed:
        _log_unattributed(symbol, steps, read_since)
        return last
    _log_unexplained(symbol, steps, read_since)
    return replace(last, unattributed=True)


def _log_external(symbol: Symbol, cursor: _SymbolCursor) -> None:
    """Log that the quantity held outside the declarations moved.

    An external share and the moment it was opened stand or go together,
    so the symbol is clear exactly when there is no moment left to name.
    A quantity left standing asks the person running the bot to close it,
    so it is an ERROR naming the command that does; its going asks nothing.
    """
    opened_at = cursor.external_opened_at
    if opened_at is None:
        logger.warning(
            f"{symbol}: the quantity no order of this strategy opened is gone"
        )
        return
    logger.error(
        f"{symbol}: {_signed_quantity(cursor.external_steps)} of the venue's "
        "position was opened by an order this strategy did not place, on "
        f"{_stamp(opened_at)}; `rtlab flatten <bot folder> --external` closes it"
    )


def _log_standing_external(symbol: Symbol, cursor: _SymbolCursor) -> None:
    logger.info(
        f"{symbol}: {_signed_quantity(cursor.external_steps)} of the venue's "
        "position is held outside this strategy"
    )


def _log_unattributed(symbol: Symbol, steps: StepCount, read_since: datetime) -> None:
    logger.warning(
        f"{symbol}: {to_quantity(steps):+g} of the venue's position was opened "
        f"before {_stamp(read_since)}, as far back as the fill history is read, "
        "and is left unattributed"
    )


def _log_unexplained(symbol: Symbol, steps: StepCount, read_since: datetime) -> None:
    logger.info(
        f"{symbol}: {_signed_quantity(steps)} of the venue's position is explained "
        f"by no fill read since {_stamp(read_since)}, and the next cycle reads the "
        "fills again"
    )


def _stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%d %H:%M UTC")


def _signed_quantity(steps: StepCount) -> str:
    """Print every digit of the quantity, signed, with no exponent."""
    return format(Decimal(repr(to_quantity(steps))).normalize(), "+f")


def _advance_cursor(cursor: _SymbolCursor, folded: Sequence[Execution]) -> None:
    newest_timestamp = folded[-1].timestamp
    folded_at_newest = {
        execution.execution_id
        for execution in folded
        if execution.timestamp == newest_timestamp
    }
    if newest_timestamp == cursor.latest_timestamp:
        cursor.seen_at_latest |= folded_at_newest
    else:
        cursor.seen_at_latest = frozenset(folded_at_newest)
    cursor.latest_timestamp = newest_timestamp


def _is_unlabelled_protection(kind: OrderType | None, tag: str | None) -> bool:
    """A bracket's protection names no tracking id either, so it is untagged."""
    return kind in _PROTECTION_KINDS and (tag is None or tag in BRACKET_SUFFIXES)


def _closed_id[T](
    held_by_id: Iterable[tuple[T, StepCount]], signed_steps: StepCount
) -> T | None:
    """Return the id a protection fill closed alone, None when none did.

    A protection reduces the position it closes and never turns it, so an id
    holding less than the fill closes did not close it alone.
    """
    closable: T | None = None
    closable_held: StepCount = 0
    closable_count = 0
    matching: T | None = None
    matching_count = 0
    for tracking_id, held in held_by_id:
        if held * signed_steps < 0:
            closable = tracking_id
            closable_held = held
            closable_count += 1
            if held == -signed_steps:
                matching = tracking_id
                matching_count += 1
    if closable_count == 1:
        return closable if abs(closable_held) >= abs(signed_steps) else None
    if matching_count == 1:
        return matching
    return None


def _protection_shares(
    held_by_id: Iterable[tuple[TrackingId, StepCount]], signed_steps: StepCount
) -> list[tuple[TrackingId, StepCount]] | None:
    """Return what each id on the side a protection fill closes holds after it.

    Each id keeps its share of what the side holds after the fill, in
    proportion to what it held, in whole steps; the steps the floor leaves
    go one each to the ids with the largest remainders, the earlier declared
    first on a tie, so the ids always sum to what the side holds. None when
    the ids on that side hold less than the fill, or nothing.

    Args:
        held_by_id: Each id declared on the fill's symbol, in declaration
            order, with the signed whole steps it holds before the fill.
        signed_steps: The fill's quantity in whole steps, negative on a sell.
    """
    closing = [
        (tracking_id, held)
        for tracking_id, held in held_by_id
        if held * signed_steps < 0
    ]
    total = sum(abs(held) for _, held in closing)
    if total == 0 or total < abs(signed_steps):
        return None
    left = total - abs(signed_steps)
    floors_and_remainders = [divmod(abs(held) * left, total) for _, held in closing]
    kept = [floor for floor, _ in floors_and_remainders]
    largest_remainder_first = sorted(
        range(len(closing)), key=lambda leg: -floors_and_remainders[leg][1]
    )
    for leg in largest_remainder_first[: left - sum(kept)]:
        kept[leg] += 1
    side = 1 if signed_steps < 0 else -1
    return [
        (tracking_id, side * steps)
        for (tracking_id, _), steps in zip(closing, kept, strict=True)
    ]


def _protection_orders(
    folded: Sequence[Execution],
) -> Iterator[tuple[int, int, StepCount]]:
    """Yield each run of the executions joined as one order, with its signed steps.

    A venue can fill one unlabelled stop-loss or take-profit in several
    executions sharing its order id, and only together are they what it
    closed, so the consecutive pieces of one such order form one run; every
    other execution, one naming no order included, is a run of its own.
    `_regrouped` has already put the pieces of each order side by side.

    Args:
        folded: A symbol's new executions in the venue's order, at least one.

    Returns:
        The positions in `folded` of each run's first and last execution, and
        the run's summed signed steps.
    """
    first = 0
    order_steps = signed_steps(folded[0])
    for index in range(1, len(folded)):
        execution = folded[index]
        steps = signed_steps(execution)
        if _same_protection_order(folded[index - 1], execution):
            order_steps += steps
        else:
            yield first, index - 1, order_steps
            first = index
            order_steps = steps
    yield first, len(folded) - 1, order_steps


def _regrouped(
    folded: list[Execution], apart: set[str]
) -> tuple[list[Execution], frozenset[str]]:
    """Return the executions with each separated protection order's pieces beside its last.

    The venue fills an unlabelled stop-loss or take-profit in pieces that
    other fills can fall between, and only together are they what the order
    closed, so each earlier piece of such an order moves to just before the
    order's last piece; every other execution keeps its place.

    Args:
        folded: A symbol's new executions in the venue's order.
        apart: The orders whose pieces keep their own places.

    Returns:
        The executions in the order to fold them, and the orders whose pieces
        moved; `folded` itself when none moved.
    """
    pieces = [
        (index, execution.order_id)
        for index, execution in enumerate(folded)
        if execution.order_id
        and execution.order_id not in apart
        and is_unlabelled_protection(execution)
    ]
    last_piece = {order_id: index for index, order_id in pieces}
    if len(last_piece) == len(pieces):
        return folded, frozenset()
    next_piece: dict[str, int] = {}
    separated: set[str] = set()
    for index, order_id in reversed(pieces):
        later = next_piece.get(order_id)
        if later is not None and later != index + 1:
            separated.add(order_id)
        next_piece[order_id] = index
    if not separated:
        return folded, frozenset()
    held: dict[str, list[Execution]] = {}
    regrouped: list[Execution] = []
    for index, execution in enumerate(folded):
        order_id = execution.order_id
        if order_id in separated and is_unlabelled_protection(execution):
            if last_piece[order_id] != index:
                held.setdefault(order_id, []).append(execution)
                continue
            regrouped.extend(held.pop(order_id))
        regrouped.append(execution)
    return regrouped, frozenset(separated)


def _same_protection_order(earlier: Execution, later: Execution) -> bool:
    order_id = later.order_id
    return (
        bool(order_id)
        and order_id == earlier.order_id
        and is_unlabelled_protection(later)
        and is_unlabelled_protection(earlier)
    )
