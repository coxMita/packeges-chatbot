"""Shared fixtures: the real MCP server, in-process, with PyPI swapped for local
packages from data/ so no test touches the network.

The server module loads the trained model and the similarity index at import,
so these tests need ml/models/ and data/ (both local, gitignored). They are
skipped, not failed, on a checkout that has neither.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "mcp_server"))
sys.path.insert(0, str(ROOT / "ml"))

HAVE_ARTIFACTS = (ROOT / "ml" / "models" / "gbdt.pkl").exists() and (ROOT / "data" / "raw").exists()

# name, version, path under data/, summary -- benign and malicious samples.
LOCAL = {
    ("pyaes", "1.6.1"): ("raw/benign/pyaes", "Pure-Python Implementation of the AES block-cipher"),
    ("0wneg", "0.9.0"): ("raw/malicious/0wneg_0.9.0_2023-05-14-0wneg-v0.9.0", "s"),
    ("1337test", "1"): ("raw/malicious/1337test_1_2023-05-03-1337test-v1", "s"),
    ("dfdfdfdfhhh", "1.0.0"): ("raw/malicious/dfdfdfdfhhh_1.0.0_2023-05-12-dfdfdfdfhhh-v1.0.0", "s"),
    ("dfdfdfdfhhh", "1.0.3"): ("raw/malicious/dfdfdfdfhhh_1.0.3_2023-05-12-dfdfdfdfhhh-v1.0.3", "s"),
}
LATEST = {"pyaes": "1.6.1", "0wneg": "0.9.0", "1337test": "1", "dfdfdfdfhhh": "1.0.3"}


def local_root(name: str, version: str) -> Path:
    return ROOT / "data" / LOCAL[(name, version)][0]


@pytest.fixture(scope="session")
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="session")
def server_mod():
    if not HAVE_ARTIFACTS:
        pytest.skip("needs a trained model in ml/models and the dataset in data/")
    import server
    return server


@pytest.fixture
def offline(server_mod, monkeypatch):
    """Serve the LOCAL packages in place of PyPI."""
    import engine as engine_mod
    from fetch import FetchedPackage, PackageNotFound, parse_spec

    async def fake_fetch(spec: str):
        name, version = parse_spec(spec)
        version = version or LATEST.get(name)
        if (name, version) not in LOCAL:
            raise PackageNotFound(f"'{name}' is not on PyPI")
        path, summary = LOCAL[(name, version)]
        tmp = Path(tempfile.mkdtemp(prefix="pkgtest-")) / "src"
        shutil.copytree(ROOT / "data" / path, tmp)
        return FetchedPackage(name=name, version=version, root=tmp, summary=summary,
                              author="someone", home_page="https://example.org/x",
                              requires_dist=[], upload_time="2023-05-14T00:00:00Z",
                              n_releases=1, sdist_bytes=1234)

    async def fake_json(self, name: str, version: str | None):
        if name not in LATEST:
            from engine import ToolFailure
            raise ToolFailure("not_found", f"'{name}' is not on PyPI")
        return {
            "info": {"name": name, "version": version or LATEST[name], "summary": "s",
                     "author": "a", "requires_dist": [
                         "pyaes>=1.0", "0wneg", "1337test ; extra == 'dev'",
                         "dfdfdfdfhhh ; python_version < '3'"]},
            "releases": {"1.0": [{"upload_time_iso_8601": "2020-01-01T00:00:00Z"}],
                         "1.1": [{"upload_time_iso_8601": "2021-01-01T00:00:00Z"}]},
        }

    monkeypatch.setattr(engine_mod, "fetch_package", fake_fetch)
    monkeypatch.setattr(engine_mod.Engine, "_pypi_json", fake_json)
    server_mod.engine._cache.clear()
    yield server_mod
    server_mod.engine._cache.clear()


async def call(server_mod, name: str, args: dict):
    """Call a tool through the MCP protocol (in-process client)."""
    from mcp import Client
    async with Client(server_mod.mcp) as c:
        res = await c.call_tool(name, args)
    text = "".join(getattr(x, "text", "") for x in res.content)
    return res.is_error, (text if res.is_error else json.loads(text))
