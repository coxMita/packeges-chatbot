"""Input validation and output sanitising for the MCP tools.

Everything a tool receives comes from a local LLM that has read text a package
author wrote, so inputs are checked against strict patterns before anything
touches the network. Everything a tool returns is data the LLM will read, so
package-controlled strings are clipped to a single short line and code is
removed outright (rule: tools never return source code or source lines).
"""

from __future__ import annotations

import re

from fetch import parse_spec, PackageNotFound

# PEP 508 / PyPI project names: letters, digits, and . _ - inside, never at the
# edges. PyPI itself caps names well below 100 characters.
NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,98}[A-Za-z0-9])?$")
# A PEP 440-shaped version: starts with a digit, then the usual characters.
VERSION_RE = re.compile(r"^v?[0-9][0-9A-Za-z.!+_-]{0,63}$")
FEATURE_RE = re.compile(r"^[a-z][a-z0-9_]{0,79}$")

# The same patterns, as JSON-schema strings for the tool input schemas.
NAME_PATTERN = NAME_RE.pattern
VERSION_PATTERN = VERSION_RE.pattern
SPEC_PATTERN = (r"^\s*[A-Za-z0-9](?:[A-Za-z0-9._-]{0,98}[A-Za-z0-9])?"
                r"(?:\s*(?:==|@|\s)\s*v?[0-9][0-9A-Za-z.!+_-]{0,63})?\s*$")


class InvalidInput(ValueError):
    """A tool argument that is not a package name, version or feature."""


def check_name(name: str) -> str:
    if not isinstance(name, str) or not NAME_RE.match(name.strip()):
        raise InvalidInput(f"not a valid PyPI package name: {clip(str(name), 60)!r}")
    return name.strip()


def check_version(version: str) -> str:
    if not isinstance(version, str) or not VERSION_RE.match(version.strip()):
        raise InvalidInput(f"not a valid version: {clip(str(version), 40)!r}")
    return version.strip().lstrip("v")


def check_spec(spec: str) -> tuple[str, str | None]:
    """`flask`, `flask==3.0.0`, `flask@3.0.0` or `flask 3.0.0` -> (name, version)."""
    try:
        name, version = parse_spec(spec)
    except PackageNotFound:
        raise InvalidInput(f"not a package spec: {clip(str(spec), 60)!r}") from None
    check_name(name)
    if version is not None:
        version = check_version(version)
    return name, version


def check_feature(feature: str, known: list[str]) -> str:
    if not isinstance(feature, str) or not FEATURE_RE.match(feature):
        raise InvalidInput(f"not a feature name: {clip(str(feature), 60)!r}")
    if feature not in known:
        raise InvalidInput(f"unknown feature {feature!r}")
    return feature


# ---- outgoing ---------------------------------------------------------------

_WS = re.compile(r"\s+")
_URL_RE = re.compile(r"^https?://[\w.-]+(?::\d+)?(?:/[\w./~%+-]*)?$")


def clip(text: str, n: int) -> str:
    """One line, at most `n` characters. Package-controlled text only ever
    leaves a tool through here, so it cannot carry layout or long payloads."""
    text = _WS.sub(" ", str(text or "")).strip()
    return text if len(text) <= n else text[: n - 1] + "…"


def clean_url(url: str) -> str:
    url = clip(url, 200)
    return url if _URL_RE.match(url) else ""


def clean_path(path: str) -> str:
    """File paths come from the archive: keep path characters only."""
    return re.sub(r"[^\w./+@-]", "", str(path or ""))[:200]


def strip_code(payload: dict) -> dict:
    """Blank every source excerpt in an analysis payload, keeping its shape.

    The /api/analyze shape is unchanged (the UI reads it as before); the code
    fields are present but empty. File paths, line numbers and call names stay:
    they say where to look without shipping what is there.
    """
    out = dict(payload)
    meta = dict(out.get("metadata") or {})
    for key, n in (("summary", 300), ("author", 120)):
        if key in meta:
            meta[key] = clip(meta[key], n)
    if "home_page" in meta:
        meta["home_page"] = clean_url(meta["home_page"])
    out["metadata"] = meta

    sim = out.get("similarity")
    if sim:
        out["similarity"] = {
            **sim,
            "matches": [{**m, "query_code": "", "known_code": "",
                         "query_file": clean_path(m.get("query_file", "")),
                         "known_file": clean_path(m.get("known_file", ""))}
                        for m in sim.get("matches", [])],
        }
    scan = out.get("file_scan")
    if scan:
        out["file_scan"] = {
            **scan,
            "files": [{**f, "path": clean_path(f.get("path", "")),
                       "hits": [{**h, "code": "", "call": clip(h.get("call", ""), 80)}
                                for h in f.get("hits", [])]}
                      for f in scan.get("files", [])],
        }
    return out
