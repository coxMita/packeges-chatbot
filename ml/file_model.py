"""File-level model: score every Python file on its own, judge a package by
its worst file.

The package model sums and maxes features over the whole package, so one
injected file in a 30-file library is diluted by the benign code around it.
This model never sees the package around a file. It scores each file from the
per-file features of ml/file_features.py, and a package gets the score of its
most suspicious file. In the shipped detector the package score is

    max( Platt(package model), Platt(file model max) )

so either view alone can raise an alarm (ml/generalize.py, config R3c: +1.7 pt
recall on never-seen families at >= 95% precision on the 2025 dev months).

Labels are a multiple-instance problem: every file of a benign package is
benign, but in a malicious package usually one file carries the payload. The
positive is approximated as the package's top-ranked file by the
ml/file_scan.py danger ranking, if it has any danger at all. The package's
other files are left out of training rather than called benign. Test, docs and
example paths are excluded everywhere: they do not run on install or import.

Nothing is executed.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from behaviour import MONOTONE_PREFIXES  # noqa: E402
from config import RANDOM_SEED  # noqa: E402

# Package-context columns are left out on purpose: the point is to judge a file
# without the package around it.
FILE_META = {"key", "path", "row", "label", "group", "pkg_n_py_files", "file_loc_share", "file_is_test"}
FILE_PARAMS = {
    "objective": "binary", "metric": "average_precision", "learning_rate": 0.05,
    "num_leaves": 31, "min_data_in_leaf": 20, "feature_fraction": 0.8,
    "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1,
    "seed": RANDOM_SEED, "num_threads": 8,
}
FILE_ROUNDS = 300
FILE_BENIGN_ZERO = 10          # random zero-danger benign files kept per package
TOP_K = 1                      # positives per malicious package
FILE_AGG = ["file_model_max", "file_model_top2_mean", "file_model_n_over_05"]
EPS = 1e-6


def file_columns(f: pd.DataFrame) -> list[str]:
    return sorted(c for c in f.columns if c not in FILE_META)


def runs_by_itself(f: pd.DataFrame) -> pd.Series:
    """Files that are not under a test/docs/example path (setup.py always counts)."""
    return (f["file_is_test"] == 0) | (f["file_is_setup"] == 1)


def fit(train_files: pd.DataFrame, cols: list[str], k: int = TOP_K, rng=None,
        threads: int = 8) -> lgb.Booster:
    """`train_files` carries `row` (package id), `label` (the package's label),
    `scan_score` and the feature columns."""
    rng = rng if rng is not None else np.random.default_rng(RANDOM_SEED)
    ben = train_files[train_files["label"] == 0]
    keep = ben["scan_score"] > 0
    zero = ben[~keep]
    r = pd.Series(rng.random(len(zero)), index=zero.index)
    zero = zero[r.groupby(zero["row"]).rank(method="first") <= FILE_BENIGN_ZERO]
    mal = train_files[(train_files["label"] == 1) & (train_files["scan_score"] > 0)]
    mal = (mal.sort_values(["row", "scan_score", "file_danger", "file_loc"],
                           ascending=[True, False, False, False]).groupby("row").head(k))
    t = pd.concat([ben[keep], zero, mal])
    X, y = t[cols].to_numpy(np.float32), t["label"].to_numpy()
    p = {**FILE_PARAMS, "num_threads": threads, "scale_pos_weight": (y == 0).sum() / max(y.sum(), 1),
         "monotone_constraints": [1 if c.startswith(MONOTONE_PREFIXES) else 0 for c in cols],
         "monotone_constraints_method": "advanced"}
    return lgb.train(p, lgb.Dataset(X, y), FILE_ROUNDS)


def aggregate(files: pd.DataFrame, prob: np.ndarray, rows: np.ndarray) -> pd.DataFrame:
    """Per-package max, top-2 mean and count over 0.5 of file probabilities;
    packages with no scored file get 0."""
    d = pd.DataFrame({"row": files["row"].to_numpy(), "p": prob})
    d = d.sort_values(["row", "p"], ascending=[True, False])
    top2 = d.groupby("row").head(2).groupby("row")["p"].mean()
    agg = d.groupby("row")["p"].agg(file_model_max="max",
                                    file_model_n_over_05=lambda s: float((s > 0.5).sum()))
    agg["file_model_top2_mean"] = top2
    return agg.reindex(rows).fillna(0.0)[FILE_AGG]


def crossfit(files: pd.DataFrame, labels: pd.Series, groups: pd.Series, train_rows: np.ndarray,
             test_rows: np.ndarray, k: int = TOP_K, threads: int = 8
             ) -> tuple[pd.DataFrame, lgb.Booster, list[str]]:
    """Aggregates for `train_rows` out-of-fold (5 grouped folds), and for
    `test_rows` from one model on all training rows (also returned). `files`
    must already exclude test paths; `labels`/`groups` are indexed by row."""
    from sklearn.model_selection import StratifiedGroupKFold
    cols = file_columns(files)
    tr_files = files[files["row"].isin(set(train_rows))].copy()
    tr_files["label"] = tr_files["row"].map(labels).to_numpy()
    rng = np.random.default_rng(RANDOM_SEED)
    y_tr, g_tr = labels.loc[train_rows].to_numpy(), groups.loc[train_rows].to_numpy()
    parts = []
    for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=RANDOM_SEED).split(y_tr, y_tr, g_tr):
        fit_rows, out_rows = set(train_rows[tr]), train_rows[va]
        model = fit(tr_files[tr_files["row"].isin(fit_rows)], cols, k, rng, threads)
        fo = files[files["row"].isin(set(out_rows))]
        parts.append(aggregate(fo, model.predict(fo[cols].to_numpy(np.float32)), out_rows))
    model = fit(tr_files, cols, k, rng, threads)
    if len(test_rows):
        ft = files[files["row"].isin(set(test_rows))]
        parts.append(aggregate(ft, model.predict(ft[cols].to_numpy(np.float32)), test_rows))
    return pd.concat(parts), model, cols


# ---- joining per-file rows to the dataset ----------------------------------------------

def dataset_file_table(df: pd.DataFrame, live: bool = False) -> pd.DataFrame:
    """ml/file_features.py rows with `row` = df["row"] of their package (and,
    with `live`, -1 - i for the i-th live package). Rows of packages that are
    in neither are dropped."""
    import json
    from build_dataset import _date_in_path
    from config import DATA, PROCESSED
    f = pd.read_parquet(PROCESSED / "file_features.parquet")
    keys = []
    for name, src in (("malicious_index.json", "datadog"), ("malregistry_index.json", "malregistry"),
                      ("benign_index.json", "pypi")):
        for r in json.loads((DATA / "raw" / name).read_text()):
            keys.append((r["package"], r.get("version", ""), r.get("source", src),
                         r.get("reported") or _date_in_path(r.get("path", "")), r["path"]))
    ix = pd.DataFrame(keys, columns=["package", "version", "source", "reported", "key"])
    m = df[["package", "version", "source", "reported", "row"]].assign(
        reported=df["reported"].fillna("")).merge(ix, on=["package", "version", "source", "reported"])
    assert m["row"].is_unique, "ambiguous package -> directory mapping"
    key_row = dict(zip(m["key"], m["row"]))
    if live:
        from live import load_index
        for i, r in enumerate(load_index()):
            key_row[r["path"]] = -1 - i
    f["row"] = f["key"].map(key_row)
    f = f[f["row"].notna()].copy()
    f["row"] = f["row"].astype(int)
    return f


# ---- combining with the package model -----------------------------------------------

def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def platt_fit(scores: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression().fit(logit(scores).reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def platt(scores, ab: tuple[float, float]) -> np.ndarray:
    a, b = ab
    return 1 / (1 + np.exp(-(a * logit(scores) + b)))


def combine(pkg, file_max, combiner: dict) -> np.ndarray:
    """The shipped score: max of the two Platt-calibrated probabilities."""
    return np.maximum(platt(pkg, combiner["package"]), platt(file_max, combiner["file"]))


def shipped_scores(gbdt: dict, d: pd.DataFrame, live: bool = False) -> np.ndarray:
    """The production score for dataset rows (or, with `live`, the rows of
    data/processed/live_features.parquet in live-index order), from the cached
    per-file features -- the offline twin of score_package."""
    p = gbdt["model"].predict(d[gbdt["feature_names"]].to_numpy(np.float32))
    if gbdt.get("file_model") is None:
        return p
    rows = np.arange(len(d))
    if live:
        f = dataset_file_table(d.iloc[:0].assign(row=[], source="", reported=""), live=True)
        f["row"] = -1 - f["row"]
    else:
        f = dataset_file_table(d.assign(row=rows))
    f = f[runs_by_itself(f)]
    cols = gbdt["file_cols"]
    worst = aggregate(f, gbdt["file_model"].predict(f[cols].to_numpy(np.float32)), rows)
    return combine(p, worst["file_model_max"].to_numpy(), gbdt["combiner"])


# ---- serving -----------------------------------------------------------------------------

def score_package(model: lgb.Booster, cols: list[str], root: Path) -> dict:
    """Per-file scores for one unpacked package, at request time.

    Returns the package's max file probability and the worst files (path and
    probability), test/docs/example paths excluded."""
    from file_features import package_rows
    rows = [r for r in package_rows(root)
            if r["file_is_test"] == 0 or r["file_is_setup"] == 1]
    if not rows:
        return {"max": 0.0, "files": []}
    X = np.array([[r.get(c, 0.0) for c in cols] for r in rows], dtype=np.float32)
    p = model.predict(X)
    order = np.argsort(-p)
    return {"max": float(p[order[0]]),
            "files": [{"path": rows[i]["path"], "probability": round(float(p[i]), 4)}
                      for i in order[:5] if not math.isnan(p[i])]}
