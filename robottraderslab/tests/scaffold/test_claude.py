import json
import os
import stat
from importlib.resources import files
from pathlib import Path

import pytest

from robottraderslab.scaffold import ClaudeSettingsError, EditedCopiesError
from robottraderslab.scaffold.claude import install_for_claude, main

_SHIPPED = files("robottraderslab") / "agents"
_SETTINGS = Path(".claude", "settings.json")
_DENY_RULE = "Read(secrets.toml)"
_ANY_DEPTH_RULE = "Read(**/secrets.toml)"
_SKILL = Path(".claude", "skills", "rtlab-implementing-strategies", "SKILL.md")
_UPGRADE_SKILL = Path(".claude", "skills", "rtlab-upgrade", "SKILL.md")
_ONBOARDING_SKILL = Path(".claude", "skills", "rtlab-onboarding", "SKILL.md")
_RULE = Path(".claude", "rules", "robottraderslab.md")


def test_the_instructions_become_a_rule_of_the_project(tmp_path):
    install_for_claude(tmp_path, force=False)

    assert (tmp_path / _RULE).read_text(encoding="utf-8") == (
        _SHIPPED / "AGENTS.md"
    ).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "skill", ["rtlab-implementing-strategies", "rtlab-onboarding", "rtlab-upgrade"]
)
def test_each_shipped_skill_lands_under_the_claude_skills(tmp_path, skill):
    install_for_claude(tmp_path, force=False)

    assert (tmp_path / ".claude" / "skills" / skill / "SKILL.md").read_text(
        encoding="utf-8"
    ) == (_SHIPPED / "skills" / skill / "SKILL.md").read_text(encoding="utf-8")


def test_the_project_instructions_are_untouched(tmp_path):
    own = tmp_path / "CLAUDE.md"
    own.write_text("mine", encoding="utf-8")

    install_for_claude(tmp_path, force=False)

    assert own.read_text(encoding="utf-8") == "mine"


def test_main_names_each_file_it_wrote(tmp_path, capsys):
    main(tmp_path, force=False)

    assert set(capsys.readouterr().out.splitlines()) == {
        f"Wrote {tmp_path / _RULE}",
        f"Wrote {tmp_path / _SKILL}",
        f"Wrote {tmp_path / _UPGRADE_SKILL}",
        f"Wrote {tmp_path / _ONBOARDING_SKILL}",
        f"Wrote {tmp_path / _SETTINGS} with the deny rule {_DENY_RULE}",
    }


def test_the_manifest_sits_beside_the_skills_and_records_the_rule(tmp_path):
    install_for_claude(tmp_path, force=False)

    recorded = json.loads(
        (tmp_path / ".claude" / "skills" / ".robottraderslab.json").read_text(
            encoding="utf-8"
        )
    )
    assert set(recorded) == {
        ".claude/rules/robottraderslab.md",
        ".claude/skills/rtlab-implementing-strategies/SKILL.md",
        ".claude/skills/rtlab-onboarding/SKILL.md",
        ".claude/skills/rtlab-upgrade/SKILL.md",
    }


def test_a_project_without_settings_gets_a_file_holding_only_the_deny_rule(tmp_path):
    main(tmp_path, force=False)

    assert json.loads((tmp_path / _SETTINGS).read_text(encoding="utf-8")) == {
        "permissions": {"deny": [_DENY_RULE]}
    }


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (
            {"model": "opus"},
            {"model": "opus", "permissions": {"deny": [_DENY_RULE]}},
        ),
        (
            {"permissions": {"allow": ["Bash(ls)"]}},
            {"permissions": {"allow": ["Bash(ls)"], "deny": [_DENY_RULE]}},
        ),
        (
            {"model": "opus", "permissions": {"deny": ["Read(notes.txt)"]}},
            {
                "model": "opus",
                "permissions": {"deny": ["Read(notes.txt)", _DENY_RULE]},
            },
        ),
    ],
    ids=["no-permissions", "no-deny", "another-deny-rule"],
)
def test_the_rule_joins_the_settings_of_the_user_and_keeps_the_rest(
    tmp_path, capsys, before, after
):
    _write_settings(tmp_path, json.dumps(before).encode())

    main(tmp_path, force=False)

    assert json.loads((tmp_path / _SETTINGS).read_text(encoding="utf-8")) == after
    assert (
        f"Added the deny rule {_DENY_RULE} to {tmp_path / _SETTINGS}"
        in capsys.readouterr().out.splitlines()
    )


def test_a_rerun_does_not_add_the_rule_twice(tmp_path, capsys):
    main(tmp_path, force=False)
    capsys.readouterr()

    main(tmp_path, force=False)

    assert json.loads((tmp_path / _SETTINGS).read_text(encoding="utf-8")) == {
        "permissions": {"deny": [_DENY_RULE]}
    }
    assert (
        f"{tmp_path / _SETTINGS} already holds the deny rule {_DENY_RULE}"
        in capsys.readouterr().out.splitlines()
    )


def test_settings_already_holding_the_rule_keep_the_formatting_of_the_user(tmp_path):
    hand_written = f'{{\n    "permissions": {{"deny": ["{_DENY_RULE}"]}}\n}}\n'
    _write_settings(tmp_path, hand_written.encode())

    main(tmp_path, force=True)

    assert (tmp_path / _SETTINGS).read_text(encoding="utf-8") == hand_written


def test_the_rule_for_the_file_at_any_depth_counts_as_the_rule(tmp_path, capsys):
    equivalent = f'{{"permissions": {{"deny": ["{_ANY_DEPTH_RULE}"]}}}}'
    _write_settings(tmp_path, equivalent.encode())

    main(tmp_path, force=False)

    assert (tmp_path / _SETTINGS).read_text(encoding="utf-8") == equivalent
    assert (
        f"{tmp_path / _SETTINGS} already holds the deny rule {_DENY_RULE}"
        in capsys.readouterr().out.splitlines()
    )


def test_the_rule_for_the_file_beside_the_settings_only_is_not_the_rule(tmp_path):
    _write_settings(tmp_path, b'{"permissions": {"deny": ["Read(./secrets.toml)"]}}')

    main(tmp_path, force=False)

    assert json.loads((tmp_path / _SETTINGS).read_text(encoding="utf-8")) == {
        "permissions": {"deny": ["Read(./secrets.toml)", _DENY_RULE]}
    }


def test_settings_saved_with_a_byte_order_mark_are_read_and_take_the_rule(tmp_path):
    _write_settings(tmp_path, b'\xef\xbb\xbf{"model": "opus"}')

    main(tmp_path, force=False)

    assert json.loads((tmp_path / _SETTINGS).read_text(encoding="utf-8")) == {
        "model": "opus",
        "permissions": {"deny": [_DENY_RULE]},
    }


def test_the_settings_are_not_recorded_in_the_manifest(tmp_path):
    main(tmp_path, force=False)

    recorded = json.loads(
        (tmp_path / ".claude" / "skills" / ".robottraderslab.json").read_text(
            encoding="utf-8"
        )
    )
    assert _SETTINGS.as_posix() not in recorded


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (b"{not json", "is not valid JSON"),
        (b"\xff\xfe{}", "is not UTF-8 text"),
        (b"[1]", "does not hold a JSON object"),
        (
            b'{"permissions": ["Read(notes.txt)"]}',
            "holds a permissions entry that is not an object",
        ),
        (
            b'{"permissions": null}',
            "holds a permissions entry that is not an object",
        ),
        (
            b'{"permissions": {"deny": "Read(notes.txt)"}}',
            "holds a permissions.deny entry that is not a list",
        ),
    ],
    ids=["not-json", "not-utf8", "not-an-object", "permissions", "null", "deny"],
)
@pytest.mark.parametrize("force", [False, True], ids=["plain", "forced"])
def test_settings_that_cannot_take_the_rule_are_refused_after_the_copies_are_written(
    tmp_path, capsys, content, reason, force
):
    _write_settings(tmp_path, content)

    with pytest.raises(ClaudeSettingsError) as refused:
        main(tmp_path, force=force)

    assert str(refused.value) == (
        f"{tmp_path / _SETTINGS} {reason}, so the deny rule {_DENY_RULE} was not "
        "added; fix it, then rerun"
    )
    assert (tmp_path / _SETTINGS).read_bytes() == content
    assert (tmp_path / _RULE).is_file()
    assert f"Wrote {tmp_path / _RULE}" in capsys.readouterr().out.splitlines()


def test_settings_that_cannot_be_written_are_refused_after_the_copies_are_written(
    tmp_path,
):
    _write_settings(tmp_path, b"{}")
    _make_read_only(tmp_path / _SETTINGS)

    with pytest.raises(ClaudeSettingsError) as refused:
        main(tmp_path, force=False)

    assert str(refused.value).startswith(f"{tmp_path / _SETTINGS} cannot be written (")
    assert str(refused.value).endswith(
        f"), so the deny rule {_DENY_RULE} was not added; fix it, then rerun"
    )
    assert (tmp_path / _RULE).is_file()


def test_a_folder_where_the_settings_belong_is_refused_after_the_copies_are_written(
    tmp_path,
):
    (tmp_path / _SETTINGS).mkdir(parents=True)

    with pytest.raises(ClaudeSettingsError, match="cannot be written"):
        main(tmp_path, force=False)

    assert (tmp_path / _RULE).is_file()


def test_a_refused_edited_copy_leaves_the_settings_unwritten(tmp_path):
    main(tmp_path, force=False)
    (tmp_path / _SETTINGS).unlink()
    (tmp_path / _RULE).write_text("mine", encoding="utf-8")

    with pytest.raises(EditedCopiesError):
        main(tmp_path, force=False)

    assert not (tmp_path / _SETTINGS).exists()


def _write_settings(project: Path, content: bytes) -> None:
    settings = project / _SETTINGS
    settings.parent.mkdir(parents=True)
    settings.write_bytes(content)


def _make_read_only(file: Path) -> None:
    file.chmod(stat.S_IREAD)
    if os.access(file, os.W_OK):
        pytest.skip("this account writes a read-only file")
