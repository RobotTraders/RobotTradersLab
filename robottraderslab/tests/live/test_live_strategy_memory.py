from datetime import UTC, datetime

from live_bot_helpers import (
    CYCLES_KEY,
    MEMORY_FOUND,
    MEMORY_STRATEGY,
    bot_loaded_from,
    bot_toml,
    cycle,
    section,
    seed_bot,
)
from live_cycle_helpers import BTC

from robottraderslab.bootstrap import BotConfig
from robottraderslab.live import run_livebot
from robottraderslab.live.runners import dry_run_livebot
from robottraderslab.live.strategy_memory import read_memory

MOMENT = datetime(2026, 1, 1, tzinfo=UTC)


def test_a_second_cycle_is_handed_what_the_first_one_left(bot_folder, venue):
    seed_bot(bot_folder, section(BTC), strategy=MEMORY_STRATEGY)

    cycle(bot_folder)
    cycle(bot_folder)

    assert MEMORY_FOUND == [{}, {CYCLES_KEY: 1}]
    stored = read_memory(bot_folder / ".rtlab" / "bot.memory.json")
    assert stored == {CYCLES_KEY: 2}


def test_a_dry_run_is_handed_the_memory_and_writes_nothing(bot_folder, venue):
    text = seed_bot(bot_folder, section(BTC), strategy=MEMORY_STRATEGY)
    cycle(bot_folder)
    memory_path = bot_folder / ".rtlab" / "bot.memory.json"
    before = memory_path.read_text()

    failures = dry_run_livebot(bot_loaded_from(bot_folder, text), MOMENT)

    assert failures == []
    assert MEMORY_FOUND[-1] == {CYCLES_KEY: 1}
    assert memory_path.read_text() == before


def test_a_bot_declared_from_text_reads_and_writes_no_file(
    bot_folder, venue, tmp_path, monkeypatch
):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    secrets_file = (bot_folder / "creds.toml").as_posix()
    head = f'name = "text-bot"\nsecrets_file = "{secrets_file}"\n'
    bot = BotConfig.from_text(
        bot_toml(section(BTC), strategy=MEMORY_STRATEGY, head=head)
    )

    run_livebot(bot)

    assert MEMORY_FOUND == [{}]
    assert list(elsewhere.iterdir()) == []
    assert not (bot_folder / ".rtlab").exists()
