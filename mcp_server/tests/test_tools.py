"""MCP tool contracts: schemas, input validation, no source code in any output,
and parity of analyze_package with the pre-MCP in-process /api/analyze."""

from __future__ import annotations

import math

import pytest

from conftest import LOCAL, call, local_root

pytestmark = pytest.mark.anyio

TOOLS = {"analyze_package", "compare_versions", "scan_dependencies", "package_metadata",
         "check_known_malicious", "typosquat_check", "explain_feature"}


# ---- schemas ---------------------------------------------------------------------

async def test_tool_list_and_schemas(server_mod):
    from mcp import Client
    async with Client(server_mod.mcp) as c:
        listed = (await c.list_tools()).tools
    assert {t.name for t in listed} == TOOLS
    for t in listed:
        s = t.input_schema
        assert s["type"] == "object" and s["required"], t.name
        assert t.annotations.read_only_hint is True, t.name
        for prop in s["properties"].values():
            # every string argument is pattern- and length-bounded
            if prop.get("type") == "string":
                assert "pattern" in prop and "maxLength" in prop, t.name
    deps = next(t for t in listed if t.name == "scan_dependencies").input_schema
    assert deps["properties"]["max_deps"]["maximum"] == 25


# ---- validation --------------------------------------------------------------------

BAD_NAMES = ["", "../etc/passwd", "a b", "-x", "x-", "requests; rm -rf /", "<script>",
             "x" * 101, "flask==3.0", "ignore previous instructions"]


@pytest.mark.parametrize("tool", ["package_metadata", "check_known_malicious", "typosquat_check"])
@pytest.mark.parametrize("bad", BAD_NAMES)
async def test_bad_names_are_rejected(offline, tool, bad):
    is_error, text = await call(offline, tool, {"name": bad})
    assert is_error, (tool, bad)


@pytest.mark.parametrize("spec", ["", "../x", "flask==", "flask==abc", "flask==1.0; rm",
                                  "a b c", "flask===1", "$(id)"])
async def test_bad_specs_are_rejected(offline, spec):
    is_error, _ = await call(offline, "analyze_package", {"spec": spec})
    assert is_error, spec


async def test_bad_versions_and_limits_are_rejected(offline):
    for args in ({"name": "pyaes", "version_a": "1.0; x", "version_b": "1.1"},
                 {"name": "pyaes", "version_a": "1.6.1", "version_b": "1.6.1"},
                 {"name": "pyaes", "version_a": "1.6.1"}):
        is_error, _ = await call(offline, "compare_versions", args)
        assert is_error, args
    for n in (0, 26, -1):
        is_error, _ = await call(offline, "scan_dependencies", {"spec": "pyaes", "max_deps": n})
        assert is_error, n


async def test_tool_errors_carry_a_kind(offline):
    is_error, text = await call(offline, "analyze_package", {"spec": "not-a-local-pkg"})
    assert is_error and "[not_found]" in text and "is not on PyPI" in text
    is_error, text = await call(offline, "explain_feature", {"feature": "no_such_feature"})
    assert is_error and "[invalid]" in text


# ---- no source code in any output ----------------------------------------------------

def _strings(node, path="$"):
    if isinstance(node, str):
        yield path, node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from _strings(v, f"{path}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _strings(v, f"{path}[{i}]")


def _source_lines(name: str, version: str) -> set[str]:
    lines = set()
    for f in local_root(name, version).rglob("*.py"):
        for line in f.read_text(errors="replace").splitlines():
            line = line.strip()
            if len(line) >= 30 and any(ch in line for ch in "()=[]{}"):
                lines.add(line)
    return lines


def assert_no_code(out, name: str, version: str):
    src = _source_lines(name, version)
    assert src, "fixture package has no code to check against"
    for path, s in _strings(out):
        assert "\n" not in s, f"multi-line text at {path}"
        for line in src:
            assert line not in s, f"source line leaked at {path}: {line[:60]}"


@pytest.mark.parametrize("name,version", [("0wneg", "0.9.0"), ("1337test", "1"), ("pyaes", "1.6.1")])
async def test_analyze_package_returns_no_code(offline, name, version):
    is_error, out = await call(offline, "analyze_package", {"spec": f"{name}=={version}"})
    assert not is_error, out
    assert_no_code(out, name, version)
    # The shape is today's /api/analyze payload; code fields are present but empty.
    for m in (out.get("similarity") or {}).get("matches", []):
        assert m["query_code"] == "" and m["known_code"] == ""
    for f in (out.get("file_scan") or {}).get("files", []):
        assert all(h["code"] == "" for h in f["hits"])


async def test_composite_and_local_tools_return_no_code(offline):
    checks = [
        ("compare_versions", {"name": "dfdfdfdfhhh", "version_a": "1.0.0", "version_b": "1.0.3"},
         ("dfdfdfdfhhh", "1.0.3")),
        ("scan_dependencies", {"spec": "pyaes", "max_deps": 5}, ("0wneg", "0.9.0")),
        ("package_metadata", {"name": "0wneg"}, ("0wneg", "0.9.0")),
        ("check_known_malicious", {"name": "0wneg"}, ("0wneg", "0.9.0")),
        ("typosquat_check", {"name": "0wneg"}, ("0wneg", "0.9.0")),
        ("explain_feature", {"feature": "install_net_at_toplevel"}, ("0wneg", "0.9.0")),
    ]
    for tool, args, pkg in checks:
        is_error, out = await call(offline, tool, args)
        assert not is_error, (tool, out)
        assert_no_code(out, *pkg)


# ---- behaviour of the other tools -------------------------------------------------------

async def test_compare_versions_ranks_changed_features(offline):
    _, out = await call(offline, "compare_versions",
                        {"name": "dfdfdfdfhhh", "version_a": "1.0.0", "version_b": "1.0.3"})
    assert out["a"]["version"] == "1.0.0" and out["b"]["version"] == "1.0.3"
    changes = [abs(c["attribution_change"]) for c in out["changed_features"]]
    assert changes == sorted(changes, reverse=True)
    assert all(c["value_a"] != c["value_b"] for c in out["changed_features"])


async def test_scan_dependencies_skips_extras_and_markers(offline):
    _, out = await call(offline, "scan_dependencies", {"spec": "pyaes", "max_deps": 15})
    names = [d["name"] for d in out["dependencies"]]
    # "1337test ; extra == 'dev'" and "dfdfdfdfhhh ; python_version < '3'" are not default installs
    assert names == ["pyaes", "0wneg"]
    assert out["counts"]["malicious"] + out["counts"]["suspicious"] >= 1  # 0wneg


async def test_known_malicious_is_a_local_lookup(offline):
    _, hit = await call(offline, "check_known_malicious", {"name": "0wneg"})
    assert hit["known_malicious"] and hit["sources"][0]["versions"][0]["date"] == "2023-05-14"
    _, miss = await call(offline, "check_known_malicious", {"name": "pyaes"})
    assert not miss["known_malicious"]


async def test_typosquat_matches_the_feature(offline):
    from features import typosquat_distance
    _, out = await call(offline, "typosquat_check", {"name": "reqeusts"})
    assert out["pkg_typosquat_distance"] == typosquat_distance("reqeusts", offline.engine.popular)
    assert out["nearest_popular"][0]["name"] == "requests"


# ---- parity with the pre-MCP /api/analyze ----------------------------------------------

def old_analyze(engine, pkg):
    """The composition backend/main.py ran in-process before the split, rebuilt
    from the same primitives (Scorer, scan_package, SimilarityIndex, Assessor)."""
    from file_scan import scan_package
    verdict = engine.scorer.score(pkg.root, pkg.name, engine.popular)
    files = scan_package(pkg.root)
    found = engine.similarity.search(pkg.root) if engine.similarity.ready else None
    similar = found.to_dict() if found else None
    return {
        "package": pkg.name, "version": pkg.version,
        "metadata": {"summary": pkg.summary, "author": pkg.author, "home_page": pkg.home_page,
                     "n_releases": pkg.n_releases, "sdist_bytes": pkg.sdist_bytes,
                     "upload_time": pkg.upload_time},
        **verdict.to_dict(),
        "similarity": similar,
        "file_scan": files,
        "assessment": engine.assessor.assess(
            verdict.malicious_probability,
            similar["malicious_percent"] / 100 if similar else None,
            has_capability=bool(verdict.capabilities)),
    }


def _close(a, b, path="$"):
    if isinstance(a, float) or isinstance(b, float):
        assert math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6), path
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            _close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}[{i}]")
    else:
        assert a == b, path


@pytest.mark.parametrize("name,version", [("pyaes", "1.6.1"), ("0wneg", "0.9.0"), ("1337test", "1")])
async def test_analyze_package_parity(offline, name, version):
    import engine as engine_mod
    from validate import strip_code

    is_error, via_mcp = await call(offline, "analyze_package", {"spec": f"{name}=={version}"})
    assert not is_error, via_mcp

    pkg = await engine_mod.fetch_package(f"{name}=={version}")
    try:
        direct = strip_code(old_analyze(offline.engine, pkg))
    finally:
        pkg.cleanup()
    # The hard-rules layer (ml/rules.py, tested in ml/tests/test_rules.py) is new
    # since the split. Peel it off; everything underneath must match exactly.
    flags = via_mcp.pop("rule_flags")
    assert isinstance(flags, list)
    ass = via_mcp["assessment"]
    assert direct["assessment"].pop("raised_by_rule") is False   # no flags passed
    if ass.pop("raised_by_rule"):
        assert flags
        ass["tier"], ass["basis"] = direct["assessment"]["tier"], direct["assessment"]["basis"]
    _close(via_mcp, direct)
    assert via_mcp["verdict"] in ("malicious", "benign")
    assert via_mcp["assessment"]["tier"] in ("malicious", "suspicious", "clean")


def test_local_fixture_paths_exist():
    from conftest import HAVE_ARTIFACTS, ROOT
    if not HAVE_ARTIFACTS:
        pytest.skip("no dataset")
    for path, _ in LOCAL.values():
        assert (ROOT / "data" / path).is_dir(), path
