"""The MCP server as clients see it: the SDK's own client, in process and over stdio (docs/specs/17)."""

import json
import os
import shutil
import subprocess
import sys

import anyio
import pytest
from typer.testing import CliRunner

from sluice import mcp_server
from sluice.cli import app
from sluice.mcp_server import TOOLS, Paths, build_server
from tests.test_mcp_server import AS_OF, NOW, make_stores

pytest.importorskip("mcp")

from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp_types.version import LATEST_HANDSHAKE_VERSION


@pytest.fixture
def paths(tmp_path):
    return make_stores(tmp_path / "made")


# Runs `sluice mcp` with this interpreter, wherever the script is installed.
SLUICE = ["-c", "from sluice.cli import app; app()", "mcp"]


def _in_repo_layout(tmp_path, paths) -> None:
    """Move the fixture's stores to where `sluice mcp` looks for them, under tmp_path."""
    default = mcp_server.DEFAULT_PATHS
    for src, dst in [
        (paths.news, default.news),
        (paths.prices, default.prices),
        (paths.statements, default.statements),
    ]:
        target = tmp_path / dst
        target.parent.mkdir(parents=True, exist_ok=True)
        src.rename(target)
    config = tmp_path / "configs" / "pipeline"
    config.mkdir(parents=True)
    shutil.copy(f"configs/pipeline/{mcp_server.CONFIG_VERSION}.toml", config)


def test_a_client_in_process_lists_the_tools_and_gets_cited_text(paths):
    async def session():
        async with Client(build_server(now=lambda: NOW, paths=paths)) as client:
            listed = await client.list_tools()
            news = await client.call_tool("search_news", {"ticker": "NVDA", "as_of": AS_OF})
            refused = await client.call_tool("search_news", {"ticker": "NVDA"})
            return listed, news, refused

    listed, news, refused = anyio.run(session)
    assert [t.name for t in listed.tools] == list(TOOLS)
    for tool in listed.tools:
        assert tool.input_schema["required"] == ["ticker", "as_of"]
    assert not news.is_error and "[N1]" in news.content[0].text
    assert refused.is_error and "as_of is required" in refused.content[0].text


def test_a_real_client_over_stdio_asks_a_past_question(tmp_path, paths):
    _in_repo_layout(tmp_path, paths)
    server = StdioServerParameters(
        command=sys.executable, args=SLUICE, cwd=str(tmp_path), env=dict(os.environ)
    )

    async def session():
        async with Client(server) as client:
            listed = await client.list_tools()
            news = await client.call_tool(
                "search_news", {"ticker": "NVDA", "as_of": AS_OF, "query": "chip revenue"}
            )
            return listed, news

    listed, news = anyio.run(session)
    assert [t.name for t in listed.tools] == list(TOOLS)
    text = news.content[0].text
    assert not news.is_error
    assert "[N1]" in text and "[N2]" in text and "at the close" not in text


def test_standard_output_carries_only_protocol_messages(tmp_path, paths):
    _in_repo_layout(tmp_path, paths)
    initialize = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": LATEST_HANDSHAKE_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    }
    done = subprocess.run(  # noqa: PLW1510  (the exit code is not the point: stdout is)
        [sys.executable, *SLUICE],
        input=json.dumps(initialize) + "\n",
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=60,
    )
    lines = [line for line in done.stdout.splitlines() if line.strip()]
    assert lines, done.stderr
    messages = [json.loads(line) for line in lines]  # anything else would not parse
    assert all(m["jsonrpc"] == "2.0" for m in messages)
    assert messages[0]["id"] == 1 and messages[0]["result"]["serverInfo"]["name"] == "sluice"


def test_without_the_stores_the_server_does_not_start_or_create_them(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["mcp"])
    assert result.exit_code == 1
    assert "Missing data/news.db, data/local/prices.db, configs/pipeline/v3.toml" in result.output
    assert list(tmp_path.iterdir()) == []


def test_without_the_sdk_the_command_says_how_to_install_it(monkeypatch):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "mcp" else real(name, *a)
    )
    result = CliRunner().invoke(app, ["mcp"])
    assert result.exit_code == 1 and "pip install 'sluice[mcp]'" in result.output


def test_other_commands_do_not_load_the_sdk():
    code = "import sys, sluice.cli, sluice.mcp_server; print('mcp' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_paths_default_to_the_repository_layout():
    assert mcp_server.DEFAULT_PATHS == Paths()
    assert str(Paths().news) == "data/news.db"
