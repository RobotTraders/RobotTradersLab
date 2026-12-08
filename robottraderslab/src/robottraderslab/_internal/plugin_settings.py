import inspect
import logging
from collections.abc import Iterable, Mapping

logger = logging.getLogger(__name__)


def report_settings_the_factory_does_not_take(
    plugin_kind: str,
    name: str,
    declared: Mapping[str, inspect.Parameter],
    settings: Iterable[str],
) -> None:
    """Log at ERROR the configured settings a plugin's factory takes no parameter for.

    The plugin is still built, on its own defaults, because a setting it
    cannot use is not a reason to stop trading.

    Args:
        plugin_kind: What the plugin is called in the line, such as
            `Exchange connector`.
        name: The plugin's name in the configuration.
        declared: The parameters of the plugin's factory.
        settings: The names of the settings the configuration gives it.
    """
    unknown = _settings_the_factory_does_not_take(declared, settings)
    if unknown:
        logger.error(
            "%s '%s' takes no %s; it will use its own defaults; remove or correct it",
            plugin_kind,
            name,
            ", ".join(f"`{setting}`" for setting in unknown),
        )


def _settings_the_factory_does_not_take(
    declared: Mapping[str, inspect.Parameter], settings: Iterable[str]
) -> list[str]:
    """Name the configured settings a plugin factory has no parameter for.

    A factory taking arbitrary keyword arguments applies the ones it names
    and swallows the rest, so a setting meant for another plugin, or a
    mistyped name, would otherwise pass for applied. A factory that declares
    nothing but a catch-all states no contract to check, and one that
    declares no catch-all refuses an unknown setting on its own.
    """
    kinds = [parameter.kind for parameter in declared.values()]
    if inspect.Parameter.VAR_KEYWORD not in kinds:
        return []
    if all(kind is inspect.Parameter.VAR_KEYWORD for kind in kinds):
        return []
    return sorted(setting for setting in settings if setting not in declared)
