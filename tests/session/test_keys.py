"""`sluice init` (docs/specs/19, task 20.4). No request leaves the machine."""

import stat

import pytest
import requests
from rich.console import Console
from typer.testing import CliRunner

from sluice import cli, paths
from sluice.session import keys

NAMES = [k.name for k in keys.KEYS]
OLD = {name: f"old-{name.lower()}" for name in NAMES}


class Service:
    """Every service at once: 401 for a key in `bad`, `status` for the rest."""

    def __init__(self, *bad: str, status: int | Exception = 200):
        self.bad, self.status, self.calls = bad, status, []

    def __call__(self, url, headers, params, timeout, allow_redirects):
        self.calls.append((url, headers, params))
        assert allow_redirects is False
        if isinstance(self.status, Exception):
            raise self.status
        response = requests.Response()
        refused = any(b in v for b in self.bad for v in headers.values())
        response.status_code = 401 if refused else self.status
        return response


def ask(answers, service, current=()):
    answers, console = list(answers), Console(record=True, width=200)
    new = keys.ask_all(console, dict(current), lambda question: answers.pop(0), service)
    assert answers == []
    return new, console.export_text()


def test_new_keys_are_checked_and_returned():
    service = Service()
    typed = [f"k-{i}" for i in range(5)]
    new, out = ask(typed, service)
    assert new == dict(zip(NAMES, typed, strict=True))
    assert [url for url, _, _ in service.calls] == [
        "https://api.deepseek.com/user/balance",
        "https://openrouter.ai/api/v1/key",
        "https://api.anthropic.com/v1/models",
        "https://finnhub.io/api/v1/company-news",
    ]  # Alpha Vantage is not asked
    assert not any(k in out for k in typed)
    assert not any(k in url + str(params) for k in typed for url, _, params in service.calls)


def test_enter_all_the_way_keeps_everything():
    new, out = ask([""] * 5, Service(), OLD)
    assert new == {}
    assert not any(value in out for value in OLD.values())


def test_enter_skips_a_key_that_was_never_set_without_a_request():
    service = Service()
    assert ask([""] * 5, service)[0] == {}
    assert service.calls == []


def test_a_refused_key_is_named_and_can_be_typed_again():
    new, out = ask(["bad-1", "good-1", "", "", "", ""], Service("bad-1"))
    assert new == {"DEEPSEEK_API_KEY": "good-1"}
    assert "DEEPSEEK_API_KEY was refused" in out and "bad-1" not in out


def test_a_refused_key_can_be_skipped_and_is_not_saved():
    assert ask(["bad-1", "", "", "", "", ""], Service("bad-1"))[0] == {}


def test_a_stored_key_that_is_refused_is_said_and_kept_on_enter():
    new, out = ask(["", "", "", "", "", ""], Service(OLD["OPENROUTER_API_KEY"]), OLD)
    assert new == {} and "OPENROUTER_API_KEY was refused" in out


@pytest.mark.parametrize(
    ("status", "said"),
    [(requests.ConnectionError("secret-url"), "ConnectionError"), (429, "HTTP 429")],
)
def test_a_key_that_cannot_be_checked_is_saved_and_said(status, said):
    new, out = ask(["k-1", "", "", "", ""], Service(status=status))
    assert new == {"DEEPSEEK_API_KEY": "k-1"}
    assert f"Could not check the key ({said})" in out and "secret-url" not in out


def test_a_pasted_text_that_is_no_key_is_asked_again():
    service = Service()
    new, out = ask(["two words", 'quo"te', "k-1", "", "", "", ""], service)
    assert new == {"DEEPSEEK_API_KEY": "k-1"} and "two words" not in out
    assert len(service.calls) == 1


# --- the file ---


def mode(path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_a_new_file_is_readable_by_its_owner_only(tmp_path):
    env = tmp_path / ".env"
    keys.save(env, {"A_KEY": "1", "B_KEY": "2"})
    assert env.read_text() == "A_KEY=1\nB_KEY=2\n" and mode(env) == 0o600
    assert list(tmp_path.iterdir()) == [env]


def test_other_lines_stay_as_they_are(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# mine\nOTHER='x y'\nexport A_KEY=old\nMY_A_KEY=z\nlast=1")
    env.chmod(0o644)
    keys.save(env, {"A_KEY": "new", "B_KEY": "b"})
    assert env.read_text() == "# mine\nOTHER='x y'\nA_KEY=new\nMY_A_KEY=z\nlast=1\nB_KEY=b\n"
    assert mode(env) == 0o600


def test_nothing_new_leaves_the_text_and_closes_the_file_to_others(tmp_path):
    env = tmp_path / ".env"
    keys.save(env, {})
    assert not env.exists()
    env.write_text("A_KEY=1")
    env.chmod(0o644)
    keys.save(env, {})
    assert env.read_text() == "A_KEY=1" and mode(env) == 0o600


def test_a_write_that_fails_leaves_the_old_file(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("A_KEY=1\n")

    def broken(*args):
        raise OSError("disk full")

    monkeypatch.setattr(keys.os, "replace", broken)
    with pytest.raises(OSError):
        keys.save(env, {"A_KEY": "2"})
    assert env.read_text() == "A_KEY=1\n" and list(tmp_path.iterdir()) == [env]


# --- the command ---


@pytest.fixture
def terminal(tmp_path, monkeypatch):
    """`sluice init` in a terminal with an empty home; call it with the answers."""
    env = tmp_path / ".env"
    monkeypatch.setattr(paths, "HOME", tmp_path)
    monkeypatch.setattr(paths, "ENV_FILE", env)
    for name in NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cli, "_in_terminal", lambda: True)
    monkeypatch.setattr(keys.ask_all, "__defaults__", (Service(),))

    def start(*answers):
        answers = list(answers)

        def getpass(question):
            answer = answers.pop(0)
            if isinstance(answer, BaseException):
                raise answer
            return answer

        monkeypatch.setattr("getpass.getpass", getpass)
        cli.init()

    return start, env


def test_init_saves_the_keys_and_shows_none(terminal, capsys):
    start, env = terminal
    start("k-1", "k-2", "k-3", "", "")
    assert (
        env.read_text() == "DEEPSEEK_API_KEY=k-1\nOPENROUTER_API_KEY=k-2\nANTHROPIC_API_KEY=k-3\n"
    )
    out = "".join(capsys.readouterr())
    assert "Ready: run sluice" in out and not any(k in out for k in ("k-1", "k-2", "k-3"))


def test_init_names_the_required_keys_still_missing(terminal, capsys):
    start, _ = terminal
    start("k-1", "", "", "", "")
    assert "still needs OPENROUTER_API_KEY, ANTHROPIC_API_KEY" in capsys.readouterr().out


@pytest.mark.parametrize("stop", [KeyboardInterrupt(), EOFError()])
def test_stopping_half_way_changes_nothing(terminal, stop):
    start, env = terminal
    env.write_text("OTHER=1\n")
    with pytest.raises(cli.typer.Exit) as stopped:
        start("k-1", stop)
    assert stopped.value.exit_code == 130 and env.read_text() == "OTHER=1\n"


def test_a_key_the_shell_sets_too_is_pointed_out(terminal, monkeypatch, capsys):
    start, _ = terminal
    monkeypatch.setenv("DEEPSEEK_API_KEY", "from-shell")
    start("k-1", "", "", "", "")
    out = capsys.readouterr().out
    assert "Your shell also sets DEEPSEEK_API_KEY" in out and "from-shell" not in out


def test_without_a_terminal_init_says_so():
    result = CliRunner().invoke(cli.app, ["init"])
    assert result.exit_code == 2 and "run it in a terminal" in result.output
