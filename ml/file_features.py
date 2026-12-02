#!/usr/bin/env python3
"""Per-file feature vectors: the package features, computed for one file.

The package model sums or maxes over files, so a single injected file in a
30-file library is diluted by the benign code around it (recall 99% for <= 6
files, 62% for 31+). Scoring every file on its own and judging a package by
its worst file removes that dilution at the source.

Each row is one Python file, scored with the *same* AST visitor, behaviour
analysis and text statistics as features.extract_features -- only the scope
differs. A few context columns say where the file sits (setup.py, __init__.py,
a test path, its share of the package's lines). `scan_score` is the
ml/file_scan.py danger ranking of the file (weighted distinct kinds of
suspicious operation, including the line-level text matches), used to pick
which files of a malicious package carry the payload.

Nothing is executed: everything is `ast.parse` and regex over text.

Usage:
    python ml/file_features.py                # -> data/processed/file_features.parquet
    python ml/file_features.py --workers 6    # default 6 (the laptop runs hot)

Resumable: finished packages are written in shards under
data/processed/file_features/ and skipped on the next run.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

import behaviour  # noqa: E402
from config import DATA, PROCESSED, RAW  # noqa: E402
from features import (  # noqa: E402
    DANGER_WEIGHTS, DENSITY_FIELDS, FILE_CATEGORIES, MIN_DENSITY_LOC, RISKY_TOKENS, _Acc,
    _counters, _Visitor, analyse_setup, iter_python_files, read_text, string_signals,
    text_signals,
)
from file_scan import WEIGHTS as SCAN_WEIGHTS, _text_hits  # noqa: E402

SHARDS = PROCESSED / "file_features"
OUT = PROCESSED / "file_features.parquet"
# Files beyond iter_python_files' cap that contain a risky token (as the
# package extractor's _scan_beyond_cap does), at most this many per package.
MAX_EXTRA_FILES = 200
SHARD_EVERY = 400
WORKER_MEMORY = 3 * 1024 ** 3

SETUP_KEYS = ("install_has_cmdclass", "install_hook_subclass", "install_toplevel_stmts",
              "install_toplevel_call", "install_exec_at_toplevel", "install_net_at_toplevel",
              "install_proc_at_toplevel")


def file_vector(text: str, rel: str, pkg_py_loc: int, pkg_n_py: int) -> dict[str, float] | None:
    """Features of one Python file. None if it does not parse."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(text)
        acc, hits = _Acc(), []
        _Visitor(acc, hits=hits).visit(tree)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    name = rel.rsplit("/", 1)[-1]
    is_setup = name == "setup.py"
    loc = text.count("\n") + 1
    counts = _counters(acc)
    cats = [c for c, fields in FILE_CATEGORIES.items() if any(counts[f] for f in fields)]

    out: dict[str, float] = {
        "call_exec": acc.exec_calls, "call_process": acc.process_calls,
        "call_network": acc.network_calls, "call_deserialize": acc.deserialize_calls,
        "call_dynamic_attr": acc.dynamic_attr, "call_dunder_access": acc.dunder_access,
        "call_chmod": acc.chmod_calls, "call_file_write": acc.file_writes,
        "call_env_read": acc.env_reads, "call_suspicious_import": acc.suspicious_imports,
        "call_import_in_function": acc.import_inside_function,
        "call_try_except_pass": acc.try_except_pass, "call_lambda": acc.lambda_count,
        "call_computed_import": acc.computed_import,
        "call_obfuscated_import": acc.obfuscated_import,
        "obf_char_code_build": acc.char_code_build,
        "decode_calls": acc.decode_calls, "decode_then_exec": acc.decode_then_exec,
        "file_categories": len(cats),
        "file_danger": sum(DANGER_WEIGHTS.get(c, 1) for c in cats),
        "file_suspicious_per_kloc": sum(counts[f] for f in DENSITY_FIELDS) * 1000
                                    / max(loc, MIN_DENSITY_LOC),
    }
    setup = analyse_setup(tree) if is_setup else dict.fromkeys(SETUP_KEYS, 0)
    out.update(setup)
    try:
        beh = behaviour.analyse_file(tree, rel, is_setup)
    except RecursionError:
        beh = {}
    for k in behaviour.BEHAVIOUR_FEATURES:
        if k.startswith(("bin_", "pth_", "script_")) or k in ("worst_file_danger", "n_danger_files"):
            continue
        out[k] = beh.get("_auto_categories", 0) if k == "autorun_categories" else beh.get(k, 0)
    out.update(text_signals([text]))
    out.update(string_signals(acc.string_literals))
    idents = acc.identifiers
    if idents:
        lens = [len(i) for i in idents]
        out["obf_ident_len_mean"] = sum(lens) / len(lens)
        out["obf_ident_single_char_ratio"] = sum(1 for n in lens if n == 1) / len(lens)
        out["obf_ident_unique_ratio"] = len(set(idents)) / len(idents)
    else:
        out["obf_ident_len_mean"] = out["obf_ident_single_char_ratio"] = out["obf_ident_unique_ratio"] = 0.0

    # Where the file sits in its package.
    out["file_loc"] = loc
    out["file_is_setup"] = float(is_setup)
    out["file_is_init"] = float(name == "__init__.py")
    out["file_depth"] = rel.count("/")
    out["file_is_test"] = float(bool(behaviour.TEST_PATH.search(rel)))
    out["file_loc_share"] = loc / max(pkg_py_loc, 1)
    out["pkg_n_py_files"] = pkg_n_py

    # file_scan.py ranking: AST hits plus line-level text hits, weighted.
    scan_cats = {c for c, _, _ in hits} | {c for c, _, _ in _text_hits(text)}
    out["scan_score"] = sum(SCAN_WEIGHTS[c] for c in scan_cats)
    return {k: float(v) for k, v in out.items()}


def package_files(root: Path) -> list[tuple[str, str]]:
    """(relative path, text) of the files the package extractor looks at:
    the capped, setup-first list, plus risky-token files beyond the cap."""
    first = iter_python_files(root)
    out = []
    for p in first:
        t = read_text(p)
        if t is not None:
            out.append((str(p.relative_to(root)), t))
    done, extra = set(first), 0
    for p in root.rglob("*.py"):
        if extra >= MAX_EXTRA_FILES:
            break
        if p in done or not p.is_file():
            continue
        t = read_text(p)
        if t and RISKY_TOKENS.search(t):
            out.append((str(p.relative_to(root)), t))
            extra += 1
    return out


def package_rows(root: Path) -> list[dict]:
    files = package_files(root)
    py_loc = sum(t.count("\n") + 1 for _, t in files)
    rows = []
    for rel, text in files:
        v = file_vector(text, rel, py_loc, len(files))
        if v is not None:
            rows.append({"path": rel, **v})
    return rows


def _limit_memory() -> None:
    """Worker initializer: a runaway package raises MemoryError in its own
    worker instead of pushing the machine into swap and the pool into a hang."""
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (WORKER_MEMORY, WORKER_MEMORY))


def _job(args: tuple[str, str]) -> tuple[str, list[dict]]:
    key, root = args
    try:
        return key, package_rows(Path(root))
    except Exception as exc:  # one bad package must not stop a 19k-package run
        print(f"[skip] {key}: {type(exc).__name__}", flush=True)
        return key, []


def all_jobs() -> list[tuple[str, str]]:
    """(key, directory) for every dataset and live package. key = index path."""
    jobs = []
    for name in ("malicious_index.json", "malregistry_index.json", "benign_index.json",
                 "live_index.json"):
        f = RAW / name
        if f.exists():
            for r in json.loads(f.read_text()):
                jobs.append((r["path"], str(DATA / r["path"])))
    return jobs


def done_keys() -> set[str]:
    keys: set[str] = set()
    for f in sorted(SHARDS.glob("keys-*.json")):
        keys |= set(json.loads(f.read_text()))
    return keys


def write_shard(rows: list[dict], keys: list[str]) -> None:
    n = len(list(SHARDS.glob("keys-*.json")))
    if rows:
        df = pd.DataFrame(rows)
        num = [c for c in df.columns if c not in ("key", "path")]
        df[num] = df[num].astype(np.float32)
        df.to_parquet(SHARDS / f"part-{n:05d}.parquet", index=False)
    # Keys last: a crash between the two re-does the shard, never loses it.
    (SHARDS / f"keys-{n:05d}.json").write_text(json.dumps(keys))


def merge() -> pd.DataFrame:
    parts = [pd.read_parquet(f) for f in sorted(SHARDS.glob("part-*.parquet"))]
    df = pd.concat(parts, ignore_index=True).fillna(0.0)
    df.to_parquet(OUT, index=False)
    return df


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="only this many packages (testing)")
    args = ap.parse_args()
    SHARDS.mkdir(parents=True, exist_ok=True)
    done = done_keys()
    jobs = [j for j in all_jobs() if j[0] not in done and Path(j[1]).is_dir()]
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"[files] {len(done)} packages done, {len(jobs)} to go, {args.workers} workers", flush=True)
    rows, keys = [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_limit_memory) as ex:
        futs = [ex.submit(_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            key, rs = fut.result()
            rows += [{"key": key, **r} for r in rs]
            keys.append(key)
            if len(keys) >= SHARD_EVERY:
                write_shard(rows, keys)
                rows, keys = [], []
                print(f"[files] {time.strftime('%H:%M:%S')} {i}/{len(jobs)}", flush=True)
    if keys:
        write_shard(rows, keys)
    df = merge()
    print(f"[done] {df['key'].nunique()} packages, {len(df)} files -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
