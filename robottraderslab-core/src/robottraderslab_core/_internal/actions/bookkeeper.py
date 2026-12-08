from collections.abc import Iterable, Mapping

from .exceptions import ActionAlreadyExistsError, ActionNotFoundError
from .members import ActionBuilder, ActionID, BaseExchangeAction, finished


class BookKeeper:
    """Collects the actions a strategy books, and the order they must run in."""

    def __init__(self) -> None:
        self._actions: dict[ActionID, BaseExchangeAction] = {}
        self._waits_for: dict[ActionID, tuple[ActionID, ...]] = {}

    def add(
        self,
        action: BaseExchangeAction | ActionBuilder[BaseExchangeAction],
        after: BaseExchangeAction | Iterable[BaseExchangeAction] | None = None,
    ) -> BaseExchangeAction:
        """
        Hand an action to the engine, to run after the candle is booked.

        Args:
            action: A finished action, or an order builder, which the
                bookkeeper finishes with its `build()`.
            after: Actions this one must follow, each already booked. Omitted,
                it follows every action ahead of it, except that, on an
                account whose cycle books an exit or a close at market, the
                engine orders the market orders, the closes at market and the
                cancels of a symbol booked without `after` among themselves:
                a close or a cancel first, then the order that starts the
                sequence delivering the most of the profiles' exits, an entry
                weighed by its worst fill, each group of orders linked by a
                symbol, a wait or a batch weighed apart; past nine market
                orders or 600 sequences weighed in a group, the first order
                by rank that leaves the capped exits of its side their room.
                It sends a limit or trigger
                exit whose size depends on the market orders of its symbol
                behind those orders. Every order of a symbol booked after a
                close of that symbol follows the close. Given, an empty
                sequence included, it follows the actions it names, and a
                limit or trigger exit whose size depends on the market orders
                of its symbol follows those orders as well.

        Returns:
            The booked action, to name in a later action's `after`.

        Raises:
            ActionAlreadyExistsError: If the action is already booked.
            ActionNotFoundError: If `after` names an action that is not booked.
            ValueError: If the builder's `build()` refuses the order.
            BotCriticalError: If the order's symbol was never declared for the
                account.
        """
        action = finished(action)
        if action.id in self._actions:
            raise ActionAlreadyExistsError(action.id)
        if after is not None:
            waits_for = _ids_of(after)
            for action_id in waits_for:
                if action_id not in self._actions:
                    raise ActionNotFoundError(action_id)
            self._waits_for[action.id] = waits_for
        self._actions[action.id] = action
        return action

    def declared_waits(self) -> dict[ActionID, tuple[ActionID, ...]]:
        """Return what each action must follow, as declared with `after`.

        Returns:
            The ids to follow, per action that declared any. An action absent
            from the mapping follows every action ahead of it in the sequence
            the engine sends.
        """
        return dict(self._waits_for)

    def list_actions(self) -> list[BaseExchangeAction]:
        """Return every booked action, in the sequence the engine sends them."""
        return list(self._actions.values())

    def _replace_actions(self, actions: Iterable[BaseExchangeAction]) -> None:
        """A wait declared on an action left out is dropped, since the executor
        never waits on an id it was not given.

        Args:
            actions: Every action to run, in the sequence to run them.
        """
        held = {action.id: action for action in actions}
        self._actions = held
        self._waits_for = {
            action_id: tuple(wait for wait in waits if wait in held)
            for action_id, waits in self._waits_for.items()
            if action_id in held
        }

    def _replace_with_waits(
        self,
        actions: Iterable[BaseExchangeAction],
        waits: Mapping[ActionID, tuple[ActionID, ...]],
    ) -> None:
        """Replace the actions and what each must follow, both wholesale.

        Args:
            actions: Every action to run, in the sequence to run them.
            waits: What each action follows, by its id; an action absent from
                it follows every action ahead of it.
        """
        self._actions = {action.id: action for action in actions}
        self._waits_for = dict(waits)


def _ids_of(
    after: BaseExchangeAction | Iterable[BaseExchangeAction],
) -> tuple[ActionID, ...]:
    if isinstance(after, BaseExchangeAction):
        return (after.id,)
    return tuple(action.id for action in after)
