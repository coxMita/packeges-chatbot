"""The analysis engine behind the MCP tools.

Loads the classifier, the similarity index, the calibration and the reference
lists once, and answers the questions the tools ask. The analysis itself is the
same composition `backend/main.py` ran in-process before the MCP split:
fetch -> Scorer -> file scan -> similarity -> Assessor. Nothing here forks that
logic; it imports the same modules.

CPU-bound work runs in a worker thread under one lock, so analyses never run in
parallel: the laptop budget is "one package at a time", and an analysis whose
caller gave up (timeout) still holds the lock until it finishes rather than
overlapping the next one.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anyio
import httpx
import numpy as np

from assess import Assessor
from config import CACHE, DOWNLOAD_TIMEOUT, HTTP_USER_AGENT, PYPI_JSON_API, RAW
from features import FEATURE_DESCRIPTIONS, _edit_distance_within, describe, typosquat_distance
from fetch import FetchedPackage, PackageNotFound, fetch_package
from file_scan import scan_package
from predict import Scorer
import rules
from similarity import SimilarityIndex
from validate import check_name, check_spec, check_version, clean_url, clip, strip_code, NAME_RE

CACHE_TTL = 600          # seconds an analysis is reused (compare/deps re-ask)
CACHE_SIZE = 64
N_POPULAR = 2000         # the typosquat reference list, as in features/training
RULES_POPULAR = 5000     # hard rules compare against a wider list (ml/rules.py)

OSSF_DIR = CACHE / "ossf-malicious-packages" / "osv" / "malicious" / "pypi"
OSSF_NAMES = CACHE / "ossf-malicious-pypi.json"
DATADOG_DIR = CACHE / "datadog-dataset" / "samples" / "pypi"
_DATE_IN_NAME = re.compile(r"(\d{4}-\d{2}-\d{2})")


def normalise(name: str) -> str:
    """PEP 503 normalised project name."""
    return re.sub(r"[-_.]+", "-", name).lower()


class ToolFailure(Exception):
    """An anticipated failure, with a short machine-readable kind.

    kinds: invalid, not_found, upstream, unavailable, timeout
    """

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


class Engine:
    def __init__(self) -> None:
        t0 = time.time()
        self.scorer = Scorer()
        self.similarity = SimilarityIndex()
        self.assessor = Assessor()
        self.popular_ranked: list[str] = []
        self.popular: set[str] = set()
        self._load_popular()
        self._known = KnownMalicious()
        self.rules_popular: list[str] = []
        self.known_good: set[str] = set()
        self._load_rule_lists()
        self._cache: OrderedDict[tuple[str, str | None], tuple[float, dict, dict]] = OrderedDict()
        self._cpu_lock = threading.Lock()
        print(f"[engine] ready in {time.time() - t0:.1f}s "
              f"(model={self.scorer.ready}, similarity={self.similarity.ready}, "
              f"calibration={self.assessor.ready}, popular={len(self.popular)})")

    def _load_popular(self) -> None:
        try:
            from acquire_benign import fetch_top_packages
            ranked = [normalise(p) for p in fetch_top_packages()[:N_POPULAR]]
            self.popular_ranked = ranked
            self.popular = set(ranked)
        except Exception as exc:  # offline, or the cache has not been built yet
            print(f"[engine] typosquat reference list unavailable ({exc}); "
                  "the pkg_typosquat_distance feature will default to 'far'")

    def _load_rule_lists(self) -> None:
        """Reference lists for the hard rules (ml/rules.py): the top 5,000
        projects to compare against, and every ranked project as known-good."""
        try:
            from acquire_benign import fetch_top_packages
            ranked = [normalise(p) for p in fetch_top_packages()]
            self.rules_popular = ranked[:RULES_POPULAR]
            self.known_good = set(ranked)
        except Exception as exc:
            print(f"[engine] rule reference lists unavailable ({exc}); "
                  "lookalike, shadowing and typosquat rules are off")

    def rule_flags(self, root: Path, name: str) -> list[dict]:
        if not self.rules_popular:
            # Without reference lists only the credential rule can run.
            return [f.to_dict() for f in rules.check_credentials(root)]
        flags = rules.check(root, name, self.rules_popular, self.known_good, self._known.names())
        return [f.to_dict() for f in flags]

    def health(self) -> dict:
        return {
            "model_loaded": self.scorer.ready,
            "n_features": len(self.scorer.feature_names),
            "similarity_ready": self.similarity.ready,
            "calibration_ready": self.assessor.ready,
            "typosquat_list": len(self.popular),
            "known_malicious_lists": self._known.sizes(),
        }

    # ---- analyze_package ------------------------------------------------------

    async def analyze(self, spec: str) -> dict:
        """The /api/analyze payload for one package, code stripped."""
        payload, _ = await self.analyze_full(spec)
        return payload

    async def analyze_full(self, spec: str) -> tuple[dict, dict]:
        """(payload, attributions). Attributions never leave the server."""
        name, version = check_spec(spec)
        if not self.scorer.ready:
            raise ToolFailure("unavailable",
                              "No trained model is loaded. Run `python ml/train_gbdt.py` first.")
        key = (normalise(name), version)
        hit = self._cache.get(key)
        if hit and time.time() - hit[0] < CACHE_TTL:
            self._cache.move_to_end(key)
            return hit[1], hit[2]

        try:
            pkg = await fetch_package(f"{name}=={version}" if version else name)
        except PackageNotFound as exc:
            raise ToolFailure("not_found", str(exc)) from None
        except httpx.HTTPError as exc:
            raise ToolFailure("upstream", f"Could not fetch from PyPI: {exc}") from None

        # Runs to completion even if the caller times out: the thread owns the
        # temp directory and deletes it.
        payload, attributions = await anyio.to_thread.run_sync(
            self._analyze_fetched, pkg, abandon_on_cancel=True)
        payload = strip_code(payload)
        self._cache[key] = (time.time(), payload, attributions)
        while len(self._cache) > CACHE_SIZE:
            self._cache.popitem(last=False)
        return payload, attributions

    def _analyze_fetched(self, pkg: FetchedPackage) -> tuple[dict, dict]:
        with self._cpu_lock:
            try:
                return self.analyze_root(pkg)
            finally:
                # The package source is untrusted and has served its purpose.
                pkg.cleanup()

    def analyze_root(self, pkg: FetchedPackage) -> tuple[dict, dict]:
        """Exactly the composition the pre-MCP /api/analyze ran (unstripped)."""
        verdict = self.scorer.score(pkg.root, pkg.name, self.popular)
        files = scan_package(pkg.root)
        try:
            flags = self.rule_flags(pkg.root, pkg.name)
        except Exception as exc:  # a red-flag check must never sink the analysis
            print(f"[rules] check failed for {pkg.name}: {exc}")
            flags = []

        similar = None
        if self.similarity.ready:
            try:
                found = self.similarity.search(pkg.root)
                similar = found.to_dict() if found else None
            except Exception as exc:  # a second opinion must never sink the first
                print(f"[similarity] search failed for {pkg.name}: {exc}")

        payload = {
            "package": pkg.name,
            "version": pkg.version,
            "metadata": {
                "summary": pkg.summary,
                "author": pkg.author,
                "home_page": pkg.home_page,
                "n_releases": pkg.n_releases,
                "sdist_bytes": pkg.sdist_bytes,
                "upload_time": pkg.upload_time,
            },
            **verdict.to_dict(),
            "similarity": similar,
            "file_scan": files,
            "rule_flags": flags,
            "assessment": self.assessor.assess(
                verdict.malicious_probability,
                similar["malicious_percent"] / 100 if similar else None,
                has_capability=bool(verdict.capabilities),
                rule_flags=flags,
            ),
        }
        return payload, verdict.attributions

    # ---- compare_versions -------------------------------------------------------

    async def compare_versions(self, name: str, version_a: str, version_b: str,
                               top: int = 10) -> dict:
        name = check_name(name)
        va, vb = check_version(version_a), check_version(version_b)
        if va == vb:
            raise ToolFailure("invalid", "version_a and version_b are the same")
        a, attr_a = await self.analyze_full(f"{name}=={va}")
        b, attr_b = await self.analyze_full(f"{name}=={vb}")

        changed = []
        for feat in sorted(set(attr_a) & set(attr_b)):
            (xa, ca), (xb, cb) = attr_a[feat], attr_b[feat]
            if xa == xb:
                continue
            changed.append({
                "feature": feat,
                "description": describe(feat),
                "value_a": round(xa, 4),
                "value_b": round(xb, 4),
                "contribution_a": round(ca, 4),
                "contribution_b": round(cb, 4),
                "attribution_change": round(cb - ca, 4),
            })
        changed.sort(key=lambda c: -abs(c["attribution_change"]))

        caps_a = {c["feature"] for c in a.get("capabilities") or []}
        caps_b = {c["feature"] for c in b.get("capabilities") or []}
        ta, tb = tier_of(a), tier_of(b)
        return {
            "name": a["package"],
            "a": compact(a),
            "b": compact(b),
            "tier_changed": ta != tb,
            # How version_b compares with version_a, in that order (the caller
            # may pass the newer release first).
            "version_b_vs_a": ("worse" if RANK[tb] > RANK[ta] else
                          "better" if RANK[tb] < RANK[ta] else
                          "worse" if b["malicious_probability"] > a["malicious_probability"] + 0.05 else
                          "better" if b["malicious_probability"] < a["malicious_probability"] - 0.05 else
                          "about the same"),
            "probability_change": round(b["malicious_probability"] - a["malicious_probability"], 4),
            "capabilities_added": sorted(caps_b - caps_a),
            "capabilities_removed": sorted(caps_a - caps_b),
            "n_features_changed": len(changed),
            "changed_features": changed[:top],
        }

    # ---- scan_dependencies -------------------------------------------------------

    async def scan_dependencies(self, spec: str, max_deps: int = 15,
                                budget_s: float = 150.0) -> dict:
        name, version = check_spec(spec)
        max_deps = max(1, min(int(max_deps), 25))
        info = await self._pypi_json(name, version)
        resolved = info["info"].get("version") or version or ""
        reqs = dependency_names(info["info"].get("requires_dist") or [])

        deadline = time.monotonic() + budget_s
        rows, skipped = [], []
        for dep_name, req_text in reqs[:max_deps]:
            if time.monotonic() > deadline:
                skipped.append({"name": dep_name, "reason": "time budget for this tool call ran out"})
                continue
            row: dict[str, Any] = {"name": dep_name, "requirement": clip(req_text, 120)}
            try:
                with anyio.fail_after(max(5.0, min(60.0, deadline - time.monotonic()))):
                    p = await self.analyze(dep_name)
                row.update(compact(p))
            except TimeoutError:
                row["error"] = "analysis timed out"
            except ToolFailure as exc:
                row["error"] = clip(str(exc), 200)
            rows.append(row)
        for dep_name, _ in reqs[max_deps:]:
            skipped.append({"name": dep_name, "reason": f"over max_deps={max_deps}"})

        counts = {"malicious": 0, "suspicious": 0, "clean": 0, "failed": 0}
        for r in rows:
            counts["failed" if "error" in r else r["tier"]] += 1
        return {
            "package": info["info"].get("name") or name,
            "version": resolved,
            "n_dependencies": len(reqs),
            "n_scanned": len(rows),
            "counts": counts,
            "dependencies": rows,
            "skipped": skipped,
            "note": "direct dependencies only (depth 1), optional extras excluded; "
                    "each dependency analysed at its latest version",
        }

    # ---- package_metadata -------------------------------------------------------

    async def package_metadata(self, name: str, max_releases: int = 20) -> dict:
        name = check_name(name)
        data = await self._pypi_json(name, None)
        info = data["info"]
        releases = []
        for ver, files in (data.get("releases") or {}).items():
            times = [f.get("upload_time_iso_8601") or f.get("upload_time") or "" for f in files]
            times = sorted(t for t in times if t)
            releases.append({
                "version": clip(ver, 64),
                "upload_time": times[0] if times else None,
                "yanked": bool(files) and all(f.get("yanked") for f in files),
                "n_files": len(files),
            })
        dated = sorted((r for r in releases if r["upload_time"]), key=lambda r: r["upload_time"])
        first = dated[0]["upload_time"] if dated else None
        latest = dated[-1]["upload_time"] if dated else None
        age = None
        if first:
            age = (datetime.now(timezone.utc) - _parse_time(first)).days
        return {
            "name": clip(info.get("name") or name, 100),
            "latest_version": clip(info.get("version") or "", 64),
            "summary": clip(info.get("summary") or "", 300),
            "author": clip(info.get("author") or info.get("author_email") or "", 120),
            "maintainer": clip(info.get("maintainer") or info.get("maintainer_email") or "", 120),
            "n_maintainers": None,
            "n_maintainers_note": "the PyPI JSON API does not expose the maintainer list",
            "home_page": clean_url(info.get("home_page") or info.get("project_url") or ""),
            "n_releases": len(releases),
            "first_release": first,
            "latest_release": latest,
            "project_age_days": age,
            "releases": list(reversed(dated))[:max_releases],
        }

    # ---- local lookups -----------------------------------------------------------

    def check_known_malicious(self, name: str) -> dict:
        return self._known.lookup(check_name(name))

    def typosquat_check(self, name: str, top: int = 5) -> dict:
        name = check_name(name)
        if not self.popular:
            raise ToolFailure("unavailable", "the popular-package reference list is not loaded")
        n = normalise(name)
        near = []
        for rank, p in enumerate(self.popular_ranked, 1):
            d = _edit_distance_within(n, p, 3)
            if d <= 3:
                near.append({"name": p, "distance": d, "popularity_rank": rank})
        near.sort(key=lambda x: (x["distance"], x["popularity_rank"]))
        dist = typosquat_distance(name, self.popular)
        return {
            "name": name,
            "is_popular": n in self.popular,
            # The exact value the classifier's feature takes for this name.
            "pkg_typosquat_distance": dist,
            "reading": ("is itself a popular package" if dist == 0 else
                        "1-2 edits from a popular name: typosquat danger zone" if dist <= 2 else
                        "3 edits from a popular name" if dist == 3 else
                        "not close to any popular name"),
            "nearest_popular": near[:top],
            "reference": f"top {len(self.popular)} PyPI packages by downloads",
        }

    def explain_feature(self, feature: str) -> dict:
        from validate import check_feature
        known = sorted(set(self.scorer.feature_names) | set(FEATURE_DESCRIPTIONS))
        feature = check_feature(feature, known)
        mal = self.scorer.reference.arrays.get(f"malicious/{feature}")
        ben = self.scorer.reference.arrays.get(f"benign/{feature}")
        training = None
        if mal is not None and ben is not None and len(mal) and len(ben):
            training = {
                "n_malicious": int(len(mal)),
                "n_benign": int(len(ben)),
                "malicious_share_nonzero": round(float((mal != 0).mean()), 4),
                "benign_share_nonzero": round(float((ben != 0).mean()), 4),
                "malicious_median": _r(np.median(mal)),
                "benign_median": _r(np.median(ben)),
                "malicious_p90": _r(np.quantile(mal, 0.9)),
                "benign_p90": _r(np.quantile(ben, 0.9)),
            }
        return {
            "feature": feature,
            "description": describe(feature),
            "used_by_model": feature in self.scorer.feature_names,
            "training": training,
        }

    async def _pypi_json(self, name: str, version: str | None) -> dict:
        url = PYPI_JSON_API.format(name=name)
        if version:
            url = url.removesuffix("/json") + f"/{version}/json"
        try:
            async with httpx.AsyncClient(timeout=DOWNLOAD_TIMEOUT, follow_redirects=True,
                                         headers={"User-Agent": HTTP_USER_AGENT}) as c:
                r = await c.get(url)
        except httpx.HTTPError as exc:
            raise ToolFailure("upstream", f"Could not reach PyPI: {exc}") from None
        if r.status_code == 404:
            raise ToolFailure("not_found", f"'{name}' is not on PyPI" if not version
                              else f"'{name}' has no version {version}")
        if r.status_code != 200:
            raise ToolFailure("upstream", f"PyPI returned HTTP {r.status_code}")
        return r.json()


# ---- helpers ---------------------------------------------------------------------

RANK = {"clean": 0, "suspicious": 1, "malicious": 2}


def tier_of(p: dict) -> str:
    a = p.get("assessment")
    return a["tier"] if a else ("malicious" if p["verdict"] == "malicious" else "clean")


def compact(p: dict) -> dict:
    """The few numbers a dependency row or a version diff needs."""
    a = p.get("assessment") or {}
    sim = p.get("similarity")
    return {
        "package": p["package"],
        "version": p["version"],
        "tier": tier_of(p),
        "verdict": p["verdict"],
        "malicious_probability": p["malicious_probability"],
        "confidence": p["confidence"],
        "chance_low": a.get("chance_low"),
        "chance_high": a.get("chance_high"),
        "similarity_malicious_percent": sim["malicious_percent"] if sim else None,
        "capabilities": [c["feature"] for c in p.get("capabilities") or []],
        "red_flags": [f["message"] for f in p.get("rule_flags") or []],
        "upload_time": (p.get("metadata") or {}).get("upload_time", ""),
    }


def dependency_names(requires_dist: list[str]) -> list[tuple[str, str]]:
    """Direct, default-install requirements: markers evaluated for this server's
    environment with no extras selected; extras-only requirements dropped."""
    from packaging.requirements import InvalidRequirement, Requirement

    seen, out = set(), []
    for text in requires_dist:
        try:
            req = Requirement(text)
        except InvalidRequirement:
            continue
        if req.marker is not None:
            try:
                if not req.marker.evaluate({"extra": ""}):
                    continue
            except Exception:
                continue
        if not NAME_RE.match(req.name):
            continue
        key = normalise(req.name)
        if key not in seen:
            seen.add(key)
            out.append((req.name, text))
    return out


def _parse_time(t: str) -> datetime:
    dt = datetime.fromisoformat(t.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _r(x: float) -> float:
    x = float(x)
    return round(x, 4) if math.isfinite(x) else 0.0


class KnownMalicious:
    """Local snapshots of the OSSF malicious-packages feed and the DataDog
    dataset, indexed by normalised name. No network."""

    def __init__(self) -> None:
        self.ossf: dict[str, Path] = {}
        self.ossf_names: set[str] = set()
        self.datadog: dict[str, list[Path]] = {}
        self.training: set[str] = set()
        try:
            if OSSF_DIR.is_dir():
                self.ossf = {normalise(d.name): d for d in OSSF_DIR.iterdir() if d.is_dir()}
            if OSSF_NAMES.exists():
                self.ossf_names = {normalise(n) for n in json.loads(OSSF_NAMES.read_text())}
            for kind in ("malicious_intent", "compromised_lib"):
                d = DATADOG_DIR / kind
                if d.is_dir():
                    for p in d.iterdir():
                        self.datadog.setdefault(normalise(p.name), []).append(p)
            idx = RAW / "malicious_index.json"
            if idx.exists():
                self.training = {normalise(r["package"]) for r in json.loads(idx.read_text())}
        except OSError as exc:
            print(f"[known] could not index the malicious lists: {exc}")

    def names(self) -> set[str]:
        """Every name on any local malicious list, normalised."""
        return set(self.ossf) | self.ossf_names | set(self.datadog) | self.training

    def sizes(self) -> dict:
        return {"ossf": len(self.ossf) or len(self.ossf_names), "datadog": len(self.datadog)}

    def lookup(self, name: str, max_versions: int = 20) -> dict:
        n = normalise(name)
        sources = []
        if n in self.ossf:
            for f in sorted(self.ossf[n].glob("*.json"))[:10]:
                try:
                    rec = json.loads(f.read_text())
                except (OSError, ValueError):
                    continue
                versions = []
                for aff in rec.get("affected", []):
                    versions += [clip(v, 64) for v in aff.get("versions", [])]
                sources.append({
                    "source": "OSSF malicious-packages",
                    "id": clip(rec.get("id", f.stem), 40),
                    "reported": (rec.get("published") or rec.get("modified") or "")[:10] or None,
                    "versions": versions[:max_versions],
                    "all_versions": not versions,
                })
        elif n in self.ossf_names:
            sources.append({"source": "OSSF malicious-packages", "id": None,
                            "reported": None, "versions": [], "all_versions": None})
        for d in self.datadog.get(n, []):
            versions = []
            for vdir in sorted(p for p in d.iterdir() if p.is_dir())[:max_versions]:
                dates = [m.group(1) for f in vdir.iterdir() if (m := _DATE_IN_NAME.search(f.name))]
                versions.append({"version": clip(vdir.name, 64), "date": min(dates) if dates else None})
            sources.append({
                "source": "DataDog malicious-software-packages-dataset",
                "category": d.parent.name,
                "versions": versions,
            })
        return {
            "name": name,
            "known_malicious": bool(sources),
            "sources": sources,
            "in_training_set": n in self.training,
            "note": "local snapshot of the lists under data/cache; absence is not proof of safety",
        }

