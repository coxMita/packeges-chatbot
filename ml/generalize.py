#!/usr/bin/env python3
"""Generalisation experiments: what makes the detector work on *unseen* data?

"Unseen" means two things here, and both are kept out of every decision:

  DEV    (chooses the configuration and the threshold)
           validation split (15%)  +  future malware reported 2025-06 .. 2025-12
  FINAL  (reported once, after the choice is made)
           test-split benign       +  future malware reported 2026-01 onwards
           + live PyPI packages absent from the dataset (ml/live.py)

Future malware comes from families whose behaviour fingerprint never appears
before the cutoff (ml/split.py), so it is the closest thing to "the next
campaign". Splitting it by time -- earlier half to choose, later half to
report -- stops the final number from being tuned on itself.

Configurations (each adds one idea, so the table reads as an ablation):

  C0  v1 features (the shipped model's)                 baseline
  C1  v2 features: + autorun reachability, data-flow, process tradecraft,
      binary/.pth/script payloads, worst-file pooling    (ml/behaviour.py)
  C2  C1 + monotone constraints: a danger signal can only raise the score,
      so a big benign-looking package cannot cancel "downloads and runs a
      binary on import"
  C3  C2 without package-shape features (file counts, LOC, README...), which
      describe the training families rather than behaviour
  C4  + the synthetic trojanised packages (ml/augment.py, incl. __init__.py
      injection): on the v2 features this LOWERED dev accuracy 95.3% -> 94.6%
      and final recall -- the model learned the injection shape. Not used.
  C5  + recency weighting (newer malware up to 2x): no measurable effect. Not used.

Decision rules (applied to the monthly-retraining scores, see rolling_scores):
  a capability *soft gate* -- the normal threshold when the code shows a
  concrete capability (behaviour.CAPABILITY), the strict 0.1%-FPR threshold
  when it shows none -- raised precision on unseen families from ~85% to ~93%
  at a few points of recall. Chosen on 2025 months, reported on 2026 months.

Usage:
    python ml/generalize.py                   # -> ml/reports/generalize.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).parent))

from config import DATA, PROCESSED, RANDOM_SEED, REPORTS  # noqa: E402
from behaviour import CAPABILITY, MONOTONE_PREFIXES  # noqa: E402
from split import dataset_splits, with_synthetic  # noqa: E402
from train_gbdt import PARAMS, threshold_at_fpr, tune_threshold  # noqa: E402

V1 = PROCESSED / "features_v1.parquet"
V2 = PROCESSED / "features.parquet"
AUG_V1 = PROCESSED / "augmented_v1.parquet"
AUG_V2 = PROCESSED / "augmented.parquet"
LIVE_V1 = DATA / "cache" / "live_eval.parquet"
LIVE_V2 = PROCESSED / "live_features.parquet"
DEV_END = "2026-01-01"          # future malware before this chooses; after it reports

SHAPE = {"pkg_n_files", "pkg_n_py_files", "pkg_loc", "pkg_loc_per_file", "pkg_py_file_ratio",
         "pkg_has_readme", "pkg_has_license", "pkg_has_tests", "pkg_parse_failures"}
N_ROUNDS, EARLY = 800, 50


def columns(df: pd.DataFrame) -> list[str]:
    meta = {"package", "version", "label", "pool", "intent_class", "source", "reported", "group",
            "host_group", "donor_group", "set", "path", "sim_share", "row", "month", "key"}
    return sorted(c for c in df.columns if c not in meta)


def live_features() -> pd.DataFrame:
    """v2 features for the stored live packages (cached)."""
    from features import extract_features
    from live import load_index
    from acquire_benign import fetch_top_packages, normalise
    idx = load_index()
    if LIVE_V2.exists():
        cached = pd.read_parquet(LIVE_V2)
        if len(cached) == len(idx):
            return cached
    popular = {normalise(p) for p in fetch_top_packages()[:2000]}
    rows = [{"package": r["package"], "version": r["version"], "set": r["set"], "label": r["label"],
             **extract_features(DATA / r["path"], r["package"], popular)} for r in idx]
    out = pd.DataFrame(rows)
    out.to_parquet(LIVE_V2, index=False)
    return out


def recency_weight(df: pd.DataFrame) -> np.ndarray:
    """1 for benign and undated rows; malware weighted up to 2x by report date."""
    w = np.ones(len(df))
    dated = (df["label"] == 1) & (df["reported"].fillna("") != "")
    days = (pd.to_datetime(df.loc[dated, "reported"], errors="coerce")
            - pd.Timestamp("2022-01-01")).dt.days.clip(lower=0).fillna(0)
    w[dated.to_numpy()] = 1 + days.to_numpy() / max(days.max(), 1)
    return w


def fit(train: pd.DataFrame, cols: list[str], monotone: bool, weights: np.ndarray | None):
    """Grouped 5-fold CV for thresholds and rounds, then one final fit."""
    X = train[cols].to_numpy(np.float32)
    y = train["label"].to_numpy()
    g = train["group"].to_numpy()
    w = np.ones(len(y)) if weights is None else weights
    params = {**PARAMS}
    if monotone:
        params["monotone_constraints"] = [1 if c.startswith(MONOTONE_PREFIXES) else 0 for c in cols]
        params["monotone_constraints_method"] = "advanced"
    oof, rounds = np.zeros(len(y)), []
    for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=RANDOM_SEED).split(X, y, g):
        spw = (1 - y[tr]).sum() / max(y[tr].sum(), 1)
        b = lgb.train({**params, "scale_pos_weight": spw},
                      lgb.Dataset(X[tr], y[tr], weight=w[tr]), N_ROUNDS,
                      valid_sets=[lgb.Dataset(X[va], y[va])],
                      callbacks=[lgb.early_stopping(EARLY, verbose=False)])
        oof[va] = b.predict(X[va], num_iteration=b.best_iteration)
        rounds.append(b.best_iteration or N_ROUNDS)
    real = (train["pool"] != "synthetic").to_numpy()
    thr = {"f05": tune_threshold(y[real], oof[real]),
           "fpr1": threshold_at_fpr(y[real], oof[real], 0.01),
           "fpr05": threshold_at_fpr(y[real], oof[real], 0.005),
           "strict": threshold_at_fpr(y[real], oof[real], 0.001)}
    spw = (1 - y).sum() / max(y.sum(), 1)
    model = lgb.train({**params, "scale_pos_weight": spw}, lgb.Dataset(X, y, weight=w),
                      max(int(np.mean(rounds)), 50))
    return model, thr, float(average_precision_score(y[real], oof[real]))


def metrics(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    pred = p >= t
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    tn, fn = int((~pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    return {"acc": (tp + tn) / max(len(y), 1), "prec": prec, "rec": rec,
            "f1": 2 * prec * rec / (prec + rec) if tp else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else float("nan"), "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def sets(df: pd.DataFrame, live: pd.DataFrame) -> dict[str, pd.DataFrame]:
    s = dataset_splits(df)
    fut = s.future
    dev_fut, fin_fut = fut[fut["reported"] < DEV_END], fut[fut["reported"] >= DEV_END]
    return {
        "train": s.train,
        "dev": pd.concat([s.val, dev_fut], ignore_index=True),
        "final": pd.concat([s.test[s.test["label"] == 0], fin_fut,
                            live.assign(group="live", pool="live", source="live", reported="")],
                           ignore_index=True),
        "final_future": fin_fut,
        "final_live_mal": live[live["label"] == 1],
        "final_live_ben": live[live["label"] == 0],
        "dev_future": dev_fut,
    }


def run(name, df, aug, live, drop=(), monotone=False, recency=False) -> dict:
    S = sets(df, live)
    cols = [c for c in columns(df) if c not in drop and c in live.columns]
    train = with_synthetic(S["train"], aug) if aug else S["train"]
    model, thr, oof_ap = fit(train, cols, monotone, recency_weight(train) if recency else None)
    row = {"config": name, "n_features": len(cols), "oof_pr_auc": oof_ap}
    pred = {k: model.predict(v[cols].to_numpy(np.float32)) for k, v in S.items() if k != "train"}
    for tname, t in {k: thr[k] for k in ("f05", "fpr1")}.items():
        for k in ("dev", "final"):
            m = metrics(S[k]["label"].to_numpy(), pred[k], t)
            for mk in ("acc", "prec", "rec", "fpr"):
                row[f"{k}_{mk}@{tname}"] = m[mk]
        for k in ("dev_future", "final_future", "final_live_mal"):
            row[f"{k}_rec@{tname}"] = float((pred[k] >= t).mean()) if len(pred[k]) else float("nan")
        row[f"final_live_ben_fpr@{tname}"] = float((pred["final_live_ben"] >= t).mean())
    row["thr_f05"], row["thr_fpr1"] = thr["f05"], thr["fpr1"]
    print(f"[{name}] dev acc {row['dev_acc@f05']:.3f} prec {row['dev_prec@f05']:.3f} "
          f"future-dev rec {row['dev_future_rec@f05']:.3f}", flush=True)
    return row


def main() -> int:
    v1, v4 = pd.read_parquet(V1), pd.read_parquet(V2)
    live1, live4 = pd.read_parquet(LIVE_V1), live_features()
    rows = [run("C0 v1 features (shipped before)", v1, AUG_V1, live1),
            run("C1 v4 features", v4, None, live4),
            run("C2 v4 + monotone (chosen)", v4, None, live4, monotone=True),
            run("C3 v4 + monotone - shape", v4, None, live4, drop=SHAPE, monotone=True)]
    table = pd.DataFrame(rows).set_index("config").T
    (REPORTS / "generalize.json").write_text(json.dumps(rows, indent=2, default=float))

    scores = rolling_scores(v4)
    scores.to_parquet(PROCESSED / "rolling_scores.parquet", index=False)
    dev, fin = scores[scores["month"] < DEV_END[:7]], scores[scores["month"] >= DEV_END[:7]]
    pd.set_option("display.width", 250)
    txt = ("# Generalisation experiments\n\n"
           f"DEV = validation + future malware reported before {DEV_END}; FINAL = test benign + "
           f"future malware from {DEV_END} + live PyPI. Thresholds come from grouped CV on the "
           "training split only.\n\n```\n" + table.round(4).to_string() + "\n```\n\n"
           "## Monthly retraining, decision rules (new-family malware vs ~1,100 benign)\n\n"
           "Choose (2025-07..12):\n\n```\n" + policy_table(dev).round(4).to_string() + "\n```\n\n"
           "Report (2026-01..08):\n\n```\n" + policy_table(fin).round(4).to_string() + "\n```\n")
    (REPORTS / "generalize.md").write_text(txt)
    print(txt)
    # The recall work's per-config table (cached scores; see recall_cli).
    recall_report()
    return 0




# ---- time-aware evaluation: monthly retraining -------------------------------

def rolling(df: pd.DataFrame, live: pd.DataFrame, start: str = "2025-07", end: str = "2026-08",
            monotone: bool = True, drop=()) -> tuple[pd.DataFrame, dict]:
    """Retrain at the start of every month on everything reported before it;
    score that month's malware from never-seen families against the fixed
    test-split benign packages (about 10x as many, so precision is tested hard).

    This is the deployment the numbers should describe: a detector retrained
    monthly meeting next month's new packages. Returns per-month rows and the
    pooled confusion matrix.
    """
    s = dataset_splits(df)
    test_benign = s.test[s.test["label"] == 0]
    benign_pool = pd.concat([s.train, s.val], ignore_index=True)
    benign_pool = benign_pool[benign_pool["label"] == 0]
    mal = df[df["label"] == 1].copy()
    mal["month"] = mal["reported"].fillna("").str[:7]
    cols = [c for c in columns(df) if c not in drop]
    rows, pooled = [], dict(tp=0, fp=0, tn=0, fn=0)
    gated = dict(tp=0, fp=0, tn=0, fn=0)
    for month in pd.period_range(start, end, freq="M").astype(str):
        before = mal[(mal["month"] < month)]          # undated ("") sorts first: treated as old
        seen = set(before["group"])
        test_mal = mal[(mal["month"] == month) & ~mal["group"].isin(seen)]
        if test_mal.empty:
            continue
        train = pd.concat([benign_pool, before[~before["group"].isin(set(test_mal["group"]))]],
                          ignore_index=True)
        model, thr, _ = fit(train, cols, monotone, None)
        t = thr["fpr1"]
        test = pd.concat([test_benign, test_mal], ignore_index=True)
        prob = model.predict(test[cols].to_numpy(np.float32))
        m = metrics(test["label"].to_numpy(), prob, t)
        mg = metrics(test["label"].to_numpy(), np.where(has_capability(test), prob, 0.0), t)
        for k in pooled:
            pooled[k] += m[k]
            gated[k] += mg[k]
        rows.append({"month": month, "n_new_family_malware": len(test_mal), "n_benign": len(test_benign),
                     "recall": m["rec"], "precision": m["prec"], "fpr": m["fpr"], "accuracy": m["acc"],
                     "threshold": t, "gated_recall": mg["rec"], "gated_precision": mg["prec"],
                     "gated_fpr": mg["fpr"]})
        print(f"[rolling] {month}: {len(test_mal)} new-family malware, recall {m['rec']:.3f}, "
              f"precision {m['prec']:.3f}, FPR {m['fpr']:.4f}", flush=True)
    return pd.DataFrame(rows), {"model only": _pooled(pooled), "with capability gate": _pooled(gated)}


def _pooled(c: dict) -> dict:
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
            "fpr": fp / max(fp + tn, 1), "accuracy": (tp + tn) / max(tp + fp + tn + fn, 1),
            # The same rates on a balanced 50/50 mix of malware and benign.
            "balanced_accuracy": 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))}


# ---- capability gate -----------------------------------------------------------

def has_capability(df: pd.DataFrame) -> np.ndarray:
    cols = [c for c in CAPABILITY if c in df.columns]
    return (df[cols].to_numpy(np.float32) > 0).any(axis=1)


# ---- decision policies, evaluated offline on recorded monthly scores ---------------

def rolling_scores(df: pd.DataFrame, start: str = "2025-07", end: str = "2026-08",
                   monotone: bool = True) -> pd.DataFrame:
    """Like rolling(), but return every scored row -- month, label, probability,
    capability flag and that month's thresholds -- so decision rules can be
    compared without retraining."""
    s = dataset_splits(df)
    test_benign = s.test[s.test["label"] == 0]
    benign_pool = pd.concat([s.train, s.val], ignore_index=True)
    benign_pool = benign_pool[benign_pool["label"] == 0]
    mal = df[df["label"] == 1].copy()
    mal["month"] = mal["reported"].fillna("").str[:7]
    cols = columns(df)
    out = []
    for month in pd.period_range(start, end, freq="M").astype(str):
        before = mal[mal["month"] < month]
        test_mal = mal[(mal["month"] == month) & ~mal["group"].isin(set(before["group"]))]
        if test_mal.empty:
            continue
        train = pd.concat([benign_pool, before[~before["group"].isin(set(test_mal["group"]))]],
                          ignore_index=True)
        model, thr, _ = fit(train, cols, monotone, None)
        test = pd.concat([test_benign, test_mal], ignore_index=True)
        rec = pd.DataFrame({"month": month, "package": test["package"].to_numpy(),
                            "label": test["label"].to_numpy(),
                            "prob": model.predict(test[cols].to_numpy(np.float32)),
                            "cap": has_capability(test)})
        for k, v in thr.items():
            rec[f"t_{k}"] = v
        out.append(rec)
        print(f"[scores] {month}: {len(test_mal)} new-family malware", flush=True)
    return pd.concat(out, ignore_index=True)


POLICIES = {
    "model @F0.5":                lambda r: r.prob >= r.t_f05,
    "model @1% FPR":              lambda r: r.prob >= r.t_fpr1,
    "model @0.5% FPR":            lambda r: r.prob >= r.t_fpr05,
    "hard gate @1% FPR":          lambda r: (r.prob >= r.t_fpr1) & r.cap,
    "soft gate @1% / strict":     lambda r: ((r.prob >= r.t_fpr1) & r.cap) | (r.prob >= r.t_strict),
    "soft gate @F0.5 / strict":   lambda r: ((r.prob >= r.t_f05) & r.cap) | (r.prob >= r.t_strict),
    "soft gate @0.5% / strict":   lambda r: ((r.prob >= r.t_fpr05) & r.cap) | (r.prob >= r.t_strict),
}


def policy_table(scores: pd.DataFrame, balanced: bool = False) -> pd.DataFrame:
    """Pooled metrics per policy. `balanced` re-weights benign rows so each
    month is a 50/50 mix -- the same rates, a different base rate."""
    scores = scores.reset_index(drop=True)
    rows = []
    for name, rule in POLICIES.items():
        pred = rule(scores).to_numpy()
        y = scores["label"].to_numpy()
        w = np.ones(len(y))
        if balanced:
            for m, g in scores.groupby("month").groups.items():
                g = np.asarray(g)
                n_mal, n_ben = (y[g] == 1).sum(), (y[g] == 0).sum()
                w[g[y[g] == 0]] = n_mal / max(n_ben, 1)
        tp = w[(pred) & (y == 1)].sum(); fp = w[(pred) & (y == 0)].sum()
        tn = w[(~pred) & (y == 0)].sum(); fn = w[(~pred) & (y == 1)].sum()
        rows.append({"policy": name, "accuracy": (tp + tn) / (tp + fp + tn + fn),
                     "precision": tp / max(tp + fp, 1e-9), "recall": tp / max(tp + fn, 1e-9),
                     "fpr": fp / max(fp + tn, 1e-9)})
    return pd.DataFrame(rows).set_index("policy")


# ---- recall on unseen families: configurations, CIs, slices -------------------
#
# Protocol, fixed in code before any of these configurations was scored:
#
#   DEV    validation split + monthly folds 2025-07..2025-12. Every keep/drop,
#          threshold and hyperparameter is chosen here.
#   FINAL  monthly folds 2026-01..2026-08 + the live PyPI set. Scored only after
#          every decision is written to ml/reports/recall_decisions.md.
#   Criterion: the highest pooled DEV-months recall over (config, decision rule)
#          pairs whose pooled DEV-months precision is >= PRECISION_BAR at the real
#          ~12 benign : 1 malware mix. A step is kept only if it beats the
#          incumbent by >= KEEP_MARGIN (about 5 of the ~540 DEV malware); less is
#          a tie, and ties go to the simpler model. The validation split is
#          ~60% malware, so it is reported as an in-distribution guard only.
#
# Each config's monthly scores are cached under data/processed/recall/<key>/, so
# a re-run only re-fits what changed.

import pickle  # noqa: E402
import os  # noqa: E402
from dataclasses import dataclass  # noqa: E402

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402

DEV_MONTHS = [f"2025-{m:02d}" for m in range(7, 13)]
FINAL_MONTHS = [f"2026-{m:02d}" for m in range(1, 9)]
RECALL_DIR = PROCESSED / "recall"
FILE_FEATURES = PROCESSED / "file_features.parquet"
PRECISION_BAR = 0.95
KEEP_MARGIN = 0.01
N_BOOT = 1000
FPR_POINTS = (0.0025, 0.005, 0.01, 0.02)
THREADS = int(os.environ.get("RECALL_THREADS", PARAMS["num_threads"]))

# "Has a payload" slice -- fixed before any new result was looked at: the
# malware shows a concrete capability (behaviour.CAPABILITY, which already
# includes decode-then-exec, exfiltration paths and exfil hosts), or any decode,
# exec, process or network call, or a hardcoded IP / throwaway TLD / URL in a
# binary. Everything else is a payload-less probe (a print, a name squat, an
# empty package), which static analysis of the code cannot call malicious.
PAYLOAD_SIGNALS = list(CAPABILITY) + ["decode_calls", "call_exec", "call_process", "call_network",
                                      "net_hardcoded_ip", "net_suspicious_tld", "bin_url_count"]

# Step 4: behaviour-only model. No obf_* text statistics, no package shape, no
# per-kloc densities (they scale with size), no style-only call counts.
BEH_PREFIXES = ("autorun_", "flow_", "proc_", "bin_", "pth_", "script_", "install_", "exfil_",
                "net_", "decode_", "worst_file_danger", "n_danger_files", "worst_file_categories")
BEH_CALLS = {"call_exec", "call_process", "call_network", "call_deserialize", "call_chmod",
             "call_file_write", "call_env_read", "call_computed_import", "call_obfuscated_import",
             "obf_char_code_build"}

# Step 3: file-level model -- shared with training and the server (ml/file_model.py).
import file_model as fm  # noqa: E402
from file_model import FILE_AGG, file_columns  # noqa: E402


@dataclass(frozen=True)
class Config:
    name: str
    weights: str = "none"        # none | sqrt | cap20         (Step 1)
    thresholds: str = "cv"       # cv | temporal               (Step 2)
    file_model: str = "none"     # none | feat | max           (Step 3)
    file_k: int = 1
    second: str = "none"         # none | rank | max           (Step 4)
    extra: bool = False          # Step 6 features
    params: str = "default"      # default | tuned             (Step 7)

    @property
    def key(self) -> str:
        return self.name.split()[0]


# Each step is defined on top of the steps kept before it (see
# ml/reports/recall_decisions.md for why each one was kept or dropped).
CONFIGS = [
    Config("R0 shipped (v4 + monotone, CV thresholds)"),
    Config("R1a family weights 1/sqrt(n)", weights="sqrt"),
    Config("R1b family weights capped at 20", weights="cap20"),
    # Step 1 dropped both (see the log); declared before Step 2 was run:
    Config("R2a forward-in-time thresholds", thresholds="temporal"),
    Config("R2b forward-in-time thresholds + 1/sqrt(n) weights", thresholds="temporal", weights="sqrt"),
    # Step 2 dropped both. Step 3 configs (file model) on top of R0:
    Config("R3a file-model features, k=1", file_model="feat", file_k=1),
    Config("R3b file-model features, k=2", file_model="feat", file_k=2),
    Config("R3c max(package, file model), k=1", file_model="max", file_k=1),
    Config("R3d max(package, file model), k=2", file_model="max", file_k=2),
    # Step 4 on top of R0 (re-run on top of Step 3 if that is kept):
    Config("R4a + behaviour-only model, rank average", second="rank"),
    Config("R4b + behaviour-only model, max of calibrated", second="max"),
    # Step 3 kept R3c; Step 4 re-run on top of it:
    Config("R4c R3c + behaviour-only model, rank average", file_model="max", second="rank"),
    Config("R4d R3c + behaviour-only model, max of calibrated", file_model="max", second="max"),
    # Step 6 added no features; Step 7 tuned R3c's package model:
    Config("R7 R3c + tuned hyperparameters", file_model="max", params="tuned"),
]
CONFIG = {c.key: c for c in CONFIGS}


# ---- data and folds ------------------------------------------------------------

def recall_frame() -> pd.DataFrame:
    df = pd.read_parquet(V2)
    df["row"] = np.arange(len(df))
    df["month"] = df["reported"].fillna("").str[:7]
    return df


def month_folds(df: pd.DataFrame) -> dict:
    """Row indices for every monthly fold and for the val / live fits, cached."""
    path = RECALL_DIR / "folds.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    s = dataset_splits(df)
    test_benign = s.test.loc[s.test["label"] == 0, "row"].to_numpy()
    pool = pd.concat([s.train, s.val])
    benign_pool = pool.loc[pool["label"] == 0, "row"].to_numpy()
    mal = df[df["label"] == 1]
    out = {"test_benign": test_benign, "months": {},
           "val_train": s.train["row"].to_numpy(), "val": s.val["row"].to_numpy(),
           "prod_train": pd.concat([s.train, s.future])["row"].to_numpy()}
    for month in DEV_MONTHS + FINAL_MONTHS:
        before = mal[mal["month"] < month]
        test_mal = mal[(mal["month"] == month) & ~mal["group"].isin(set(before["group"]))]
        train_mal = before[~before["group"].isin(set(test_mal["group"]))]
        train = np.concatenate([benign_pool, train_mal["row"].to_numpy()])
        # Leakage guards: no malware family on both sides; no benign package
        # group on both sides. Two mixed groups exist, as in the shipped
        # evaluation, and both can only make the test harder: `ultralytics`
        # (a clean release in test-benign, compromised ones in malware training)
        # and `fpt-gui-lib` (a clean release in benign training, a compromised
        # one as 2025-09 new-family malware).
        assert not set(train_mal["group"]) & set(test_mal["group"])
        assert not set(df["group"].iloc[benign_pool]) & set(df["group"].iloc[test_benign])
        out["months"][month] = {"train": train, "test_mal": test_mal["row"].to_numpy()}
    RECALL_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


def payload_flag(df: pd.DataFrame) -> np.ndarray:
    cols = [c for c in PAYLOAD_SIGNALS if c in df.columns]
    return (df[cols].to_numpy(np.float32) > 0).any(axis=1)


def family_weights(train: pd.DataFrame, mode: str) -> np.ndarray:
    """Step 1: down-weight big campaigns, keeping total malware weight (and so
    scale_pos_weight) unchanged."""
    w = np.ones(len(train))
    if mode == "none":
        return w
    mal = (train["label"] == 1).to_numpy()
    g = train.loc[mal, "group"]
    size = g.map(g.value_counts()).to_numpy(float)
    wm = 1 / np.sqrt(size) if mode == "sqrt" else np.minimum(1.0, 20 / size)
    w[mal] = wm * mal.sum() / wm.sum()
    return w


def cal_splits(train: pd.DataFrame, mode: str, month: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Where threshold-setting scores come from.

    cv        grouped 5-fold out-of-fold scores (in-distribution: the shipped way)
    temporal  one forward-in-time holdout: malware of families first seen in the
              3 months before `month`, plus a grouped 20% of the benign packages
    """
    y, g = train["label"].to_numpy(), train["group"].to_numpy()
    if mode == "cv":
        return list(StratifiedGroupKFold(5, shuffle=True, random_state=RANDOM_SEED).split(y, y, g))
    mal = y == 1
    first = train[mal].groupby("group")["month"].min()
    lo = str(pd.Period(month) - 3)
    new_fams = set(first[(first >= lo) & (first < month) & (first != "")].index)
    ho_mal = mal & train["group"].isin(new_fams).to_numpy()
    ben = np.where(~mal)[0]
    _, ho = next(GroupShuffleSplit(1, test_size=0.2, random_state=RANDOM_SEED).split(ben, groups=g[ben]))
    ho_mask = ho_mal.copy()
    ho_mask[ben[ho]] = True
    return [(np.where(~ho_mask)[0], np.where(ho_mask)[0])]


# ---- models --------------------------------------------------------------------

def _params(cols: list[str], cfg: Config, monotone: bool = True) -> dict:
    p = dict(PARAMS)
    if cfg.params == "tuned" and (REPORTS / "gbdt_params.json").exists():
        p.update(json.loads((REPORTS / "gbdt_params.json").read_text()))
    p["num_threads"] = THREADS
    if monotone:
        p["monotone_constraints"] = [1 if c.startswith(MONOTONE_PREFIXES) else 0 for c in cols]
        p["monotone_constraints_method"] = "advanced"
    return p


def _spw(y: np.ndarray, w: np.ndarray) -> float:
    return float(w[y == 0].sum() / max(w[y == 1].sum(), 1e-9))


def component(train: pd.DataFrame, tests: list[pd.DataFrame], cols: list[str], params: dict,
              w: np.ndarray, splits) -> tuple[np.ndarray, list[np.ndarray]]:
    """Threshold-setting scores on the split rows, then one fit on all of
    `train` at the average early-stopped round count, scored on `tests`."""
    X, y = train[cols].to_numpy(np.float32), train["label"].to_numpy()
    cal, rounds = np.zeros(len(y)), []
    for tr, va in splits:
        b = lgb.train({**params, "scale_pos_weight": _spw(y[tr], w[tr])},
                      lgb.Dataset(X[tr], y[tr], weight=w[tr]), N_ROUNDS,
                      valid_sets=[lgb.Dataset(X[va], y[va])],
                      callbacks=[lgb.early_stopping(EARLY, verbose=False)])
        cal[va] = b.predict(X[va], num_iteration=b.best_iteration)
        rounds.append(b.best_iteration or N_ROUNDS)
    model = lgb.train({**params, "scale_pos_weight": _spw(y, w)}, lgb.Dataset(X, y, weight=w),
                      max(int(np.mean(rounds)), 50))
    idx = np.concatenate([va for _, va in splits])
    return cal[idx], [model.predict(t[cols].to_numpy(np.float32)) for t in tests]


def _platt(cal: np.ndarray, y: np.ndarray):
    lr = LogisticRegression().fit(_logit(cal).reshape(-1, 1), y)
    return lambda s: lr.predict_proba(_logit(s).reshape(-1, 1))[:, 1]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _ecdf(cal: np.ndarray):
    ref = np.sort(cal)
    return lambda s: np.searchsorted(ref, s, side="right") / len(ref)


def combine(how: str, cal_a, cal_b, tests_a, tests_b, y_cal):
    """Two components -> one score, the mapping fitted on threshold-setting rows."""
    if how == "rank":
        fa, fb = _ecdf(cal_a), _ecdf(cal_b)
    else:   # max of Platt-calibrated probabilities
        fa, fb = _platt(cal_a, y_cal), _platt(cal_b, y_cal)
    op = (lambda a, b: (a + b) / 2) if how == "rank" else np.maximum
    return op(fa(cal_a), fb(cal_b)), [op(fa(a), fb(b)) for a, b in zip(tests_a, tests_b)]


def beh_columns(cols: list[str]) -> list[str]:
    return [c for c in cols if (c.startswith(BEH_PREFIXES) or c in BEH_CALLS)
            and not c.endswith("_per_kloc")]


# ---- file-level model (Step 3) ----------------------------------------------------

_FILES: pd.DataFrame | None = None


def file_table(df: pd.DataFrame, live: bool = False) -> pd.DataFrame:
    """Per-file rows joined to dataset rows (`row`), cached for the process."""
    global _FILES
    if _FILES is None:
        _FILES = fm.dataset_file_table(df, live=live)
    return _FILES


_aggregate = fm.aggregate


def file_scores(df: pd.DataFrame, train_rows: np.ndarray, test_rows: np.ndarray, k: int,
                tag: str) -> pd.DataFrame:
    """Package aggregates of the file model: cross-fitted (5 grouped folds) for
    training rows, from a model on all training rows for test rows. Cached."""
    path = RECALL_DIR / "filefeat" / f"k{k}" / f"{tag}.parquet"
    if path.exists():
        return pd.read_parquet(path).set_index("row")
    f = file_table(df, live=True)
    f = f[fm.runs_by_itself(f)]
    lab = pd.Series(df["label"].to_numpy(), index=df["row"].to_numpy())
    grp = pd.Series(df["group"].to_numpy(), index=df["row"].to_numpy())
    out, _, _ = fm.crossfit(f, lab, grp, train_rows, test_rows, k, THREADS)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.reset_index().to_parquet(path, index=False)
    return out


# ---- one fold, end to end ------------------------------------------------------------

def score_fold(cfg: Config, df: pd.DataFrame, train_rows: np.ndarray, tests: list[pd.DataFrame],
               month: str, tag: str) -> tuple[list[np.ndarray], dict]:
    """Fit `cfg` on `train_rows`; return each test frame's scores and thresholds."""
    train = df.set_index("row").loc[train_rows].reset_index()
    cols = columns(df)
    if cfg.file_model != "none":
        test_rows = np.concatenate([t["row"].to_numpy() for t in tests])
        fs = file_scores(df, train_rows, test_rows, cfg.file_k, tag)
        train = train.join(fs, on="row")
        tests = [t.join(fs, on="row") for t in tests]
    if cfg.file_model == "feat":
        cols = cols + FILE_AGG
    w = family_weights(train, cfg.weights)
    splits = cal_splits(train, cfg.thresholds, month)
    y_cal = train["label"].to_numpy()[np.concatenate([va for _, va in splits])]
    cal, out = component(train, tests, cols, _params(cols, cfg), w, splits)
    if cfg.file_model == "max":
        idx = np.concatenate([va for _, va in splits])
        cal, out = combine("max", cal, train["file_model_max"].to_numpy()[idx], out,
                           [t["file_model_max"].to_numpy() for t in tests], y_cal)
    if cfg.second != "none":
        bcols = beh_columns(cols)
        cal_b, out_b = component(train, tests, bcols, _params(bcols, cfg), w, splits)
        cal, out = combine(cfg.second, cal, cal_b, out, out_b, y_cal)
    thr = {"f05": tune_threshold(y_cal, cal), "fpr1": threshold_at_fpr(y_cal, cal, 0.01),
           "fpr05": threshold_at_fpr(y_cal, cal, 0.005), "strict": threshold_at_fpr(y_cal, cal, 0.001)}
    return out, thr


def _frame(test: pd.DataFrame, prob: np.ndarray, thr: dict, month: str) -> pd.DataFrame:
    rec = pd.DataFrame({"month": month, "row": test["row"].to_numpy(),
                        "package": test["package"].to_numpy(), "group": test["group"].to_numpy(),
                        "label": test["label"].to_numpy(), "prob": prob,
                        "cap": has_capability(test), "payload": payload_flag(test),
                        "n_py": test["pkg_n_py_files"].to_numpy()})
    for k, v in thr.items():
        rec[f"t_{k}"] = v
    return rec


def config_scores(cfg: Config, part: str) -> pd.DataFrame:
    """Monthly scores for DEV or FINAL months (cached per month)."""
    df = recall_frame()
    folds = month_folds(df)
    by_row = df.set_index("row", drop=False)
    benign = by_row.loc[folds["test_benign"]]
    out = []
    for month in (DEV_MONTHS if part == "dev" else FINAL_MONTHS):
        path = RECALL_DIR / cfg.key / f"{month}.parquet"
        if not path.exists():
            fold = folds["months"][month]
            test = pd.concat([benign, by_row.loc[fold["test_mal"]]], ignore_index=True)
            (prob,), thr = score_fold(cfg, df, fold["train"], [test], month, month)
            path.parent.mkdir(parents=True, exist_ok=True)
            _frame(test, prob, thr, month).to_parquet(path, index=False)
            print(f"[{cfg.key}] {month}: {len(fold['test_mal'])} new-family malware scored", flush=True)
        out.append(pd.read_parquet(path))
    return pd.concat(out, ignore_index=True)


def val_scores(cfg: Config) -> pd.DataFrame:
    """In-distribution guard: fit on the train split, score the validation split."""
    path = RECALL_DIR / cfg.key / "val.parquet"
    if not path.exists():
        df = recall_frame()
        folds = month_folds(df)
        val = df.set_index("row", drop=False).loc[folds["val"]].reset_index(drop=True)
        (prob,), thr = score_fold(cfg, df, folds["val_train"], [val], "2025-06", "val")
        _frame(val, prob, thr, "val").to_parquet(path, index=False)
    return pd.read_parquet(path)


def live_scores(cfg: Config) -> pd.DataFrame:
    """FINAL only: the production recipe (train + future split) on live PyPI."""
    path = RECALL_DIR / cfg.key / "live.parquet"
    if not path.exists():
        df = recall_frame()
        folds = month_folds(df)
        live = live_features().reset_index(drop=True)
        live = live.assign(row=-1 - np.arange(len(live)), group="live:" + live["package"],
                           month="", reported="")
        (prob,), thr = score_fold(cfg, df, folds["prod_train"], [live], "2026-09", "live")
        fr = _frame(live, prob, thr, "live")
        fr["set"] = live["set"].to_numpy()
        fr.to_parquet(path, index=False)
    return pd.read_parquet(path)


# ---- metrics: pooled, bootstrapped, sliced ------------------------------------------

def _counts(y, pred):
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    return tp, fp, fn, tn


def bootstrap_ci(scores: pd.DataFrame, pred: np.ndarray, n: int = N_BOOT) -> dict:
    """95% CIs by family-cluster bootstrap: malware families resampled with
    replacement (a family is one cluster however many copies it has), benign
    packages resampled independently (each across all the months it is in)."""
    rng = np.random.default_rng(RANDOM_SEED)
    y = scores["label"].to_numpy()
    mal, ben = y == 1, y == 0
    fam, _ = pd.factorize(scores.loc[mal, "group"])
    tp_f = np.bincount(fam, pred[mal].astype(float))
    n_f = np.bincount(fam).astype(float)
    pk, _ = pd.factorize(scores.loc[ben, "row"])
    fp_b = np.bincount(pk, pred[ben].astype(float))
    n_b = np.bincount(pk).astype(float)
    W = rng.multinomial(len(n_f), np.full(len(n_f), 1 / len(n_f)), size=n)
    V = rng.multinomial(len(n_b), np.full(len(n_b), 1 / len(n_b)), size=n)
    TP, P, FP, N = W @ tp_f, W @ n_f, V @ fp_b, V @ n_b
    # Re-scale benign draws to the observed benign count so precision keeps the real mix.
    rec, fpr = TP / P, FP / N
    prec = TP / np.maximum(TP + FP * (ben.sum() / N), 1e-9)
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]  # noqa: E731
    return {"recall_ci": q(rec), "precision_ci": q(prec), "fpr_ci": q(fpr)}


def recall_at_fpr(scores: pd.DataFrame, fpr: float, mask: np.ndarray | None = None) -> float:
    """Ranking quality without a fitted threshold: per month, cut at the score
    that gives `fpr` on that month's benign packages, then pool the malware."""
    tp = n = 0
    for _, g in scores.groupby("month"):
        y, p = g["label"].to_numpy(), g["prob"].to_numpy()
        t = threshold_at_fpr(y, p, fpr)
        m = y == 1 if mask is None else (y == 1) & mask[g.index.to_numpy()]
        tp += int((p[m] >= t).sum())
        n += int(m.sum())
    return tp / max(n, 1)


def summarise(scores: pd.DataFrame, policy: str, ci: bool = True) -> dict:
    scores = scores.reset_index(drop=True)
    pred = POLICIES[policy](scores).to_numpy()
    y = scores["label"].to_numpy()
    tp, fp, fn, tn = _counts(y, pred)
    pay = scores["payload"].to_numpy()
    out = {"policy": policy, "n_mal": int((y == 1).sum()), "tp": tp, "fp": fp,
           "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
           "fpr": fp / max(fp + tn, 1),
           "recall_payload": float(pred[(y == 1) & pay].mean()),
           "recall_no_payload": float(pred[(y == 1) & ~pay].mean()) if ((y == 1) & ~pay).any() else float("nan"),
           "n_payload": int(((y == 1) & pay).sum()), "n_no_payload": int(((y == 1) & ~pay).sum())}
    for f in FPR_POINTS:
        out[f"recall@{f:.2%}fpr"] = recall_at_fpr(scores, f)
    out["payload_recall@1%fpr"] = recall_at_fpr(scores, 0.01, pay)
    if ci:
        out.update(bootstrap_ci(scores, pred))
    return out


def choose_rule(dev: pd.DataFrame) -> tuple[str | None, pd.DataFrame]:
    """The pre-declared criterion: highest DEV recall at DEV precision >= bar."""
    tab = policy_table(dev)
    ok = tab[tab["precision"] >= PRECISION_BAR]
    return (ok["recall"].idxmax() if len(ok) else None), tab


def run_dev(cfg: Config) -> dict:
    dev = config_scores(cfg, "dev")
    rule, tab = choose_rule(dev)
    val = val_scores(cfg)
    res = {"config": cfg.name, "rule": rule, "policies": tab.round(4).reset_index().to_dict("records")}
    if rule:
        res["dev"] = summarise(dev, rule)
        res["val"] = summarise(val, rule, ci=False)
    # Rule-free ranking quality is reported whatever the rule.
    res["dev_ranking"] = {f"recall@{f:.2%}fpr": recall_at_fpr(dev, f) for f in FPR_POINTS}
    (RECALL_DIR / cfg.key / "dev.json").write_text(json.dumps(res, indent=2, default=float))
    return res


def run_final(cfg: Config, rule: str) -> dict:
    """Only after the DEV decision is logged. `rule` is the one chosen on DEV."""
    fin = config_scores(cfg, "final")
    live = live_scores(cfg)
    lp = POLICIES[rule](live.reset_index(drop=True)).to_numpy()
    lm, lb = live["label"].to_numpy() == 1, live["label"].to_numpy() == 0
    res = {"config": cfg.name, "rule": rule, "final": summarise(fin, rule),
           "live_mal_caught": int(lp[lm].sum()), "live_mal_n": int(lm.sum()),
           "live_ben_flagged": int(lp[lb].sum()), "live_ben_n": int(lb.sum()),
           "final_policies": policy_table(fin).round(4).reset_index().to_dict("records")}
    (RECALL_DIR / cfg.key / "final.json").write_text(json.dumps(res, indent=2, default=float))
    return res


def _fmt_dev(r: dict) -> str:
    d = r.get("dev")
    if not d:
        return f"{r['config']}: no rule reaches {PRECISION_BAR:.0%} DEV precision; ranking {r['dev_ranking']}"
    return (f"{r['config']}\n  rule {r['rule']}: DEV recall {d['recall']:.4f} {d['recall_ci']} "
            f"precision {d['precision']:.4f} {d['precision_ci']} FPR {d['fpr']:.4f}\n"
            f"  payload {d['recall_payload']:.4f} (n={d['n_payload']}) / no payload "
            f"{d['recall_no_payload']:.4f} (n={d['n_no_payload']}); recall@1%FPR {d['recall@1.00%fpr']:.4f}\n"
            f"  val (in-distribution) recall {r['val']['recall']:.4f} precision {r['val']['precision']:.4f}")


def tune_recall(base: Config, trials: int = 30) -> dict:
    """Step 7: random search over the package model's hyperparameters. The
    objective is the selection criterion itself -- pooled DEV-months recall of
    the best rule at >= 95% DEV precision (0 if none qualifies). FINAL is never
    scored here. The best set goes to ml/reports/gbdt_params.json."""
    import random
    from dataclasses import replace
    from experiment import SEARCH_SPACE
    global PARAMS
    default = dict(PARAMS)
    rng = random.Random(RANDOM_SEED)
    log = []
    best, best_rec = {}, -1.0
    for i in range(trials + 1):
        trial = {} if i == 0 else {k: rng.choice(v) for k, v in SEARCH_SPACE.items()}
        PARAMS = {**default, **trial}
        cfg = replace(base, name=f"R7t{i:02d} tuning trial")
        try:
            rule, tab = choose_rule(config_scores(cfg, "dev"))
        finally:
            PARAMS = default
        rec = float(tab.loc[rule, "recall"]) if rule else 0.0
        prec = float(tab.loc[rule, "precision"]) if rule else float("nan")
        log.append({"trial": i, **trial, "rule": rule, "dev_recall": rec, "dev_precision": prec})
        mark = ""
        if rec > best_rec:
            best, best_rec, mark = trial, rec, "  <- best"
        print(f"[tune] {i:>2}/{trials} DEV recall {rec:.4f} precision {prec:.4f} ({rule}){mark}", flush=True)
    (REPORTS / "gbdt_params.json").write_text(json.dumps(best, indent=2))
    pd.DataFrame(log).to_csv(REPORTS / "recall_tuning.csv", index=False)
    return best


def recall_report() -> str:
    """One row per configuration from the cached dev.json / final.json, with
    the shipped (R0) and chosen (R7) headlines -> ml/reports/recall.md."""
    pct = lambda v: f"{100 * v:.1f}"  # noqa: E731
    ci = lambda c: f"[{pct(c[0])}, {pct(c[1])}]"  # noqa: E731
    lines = ["| config | DEV rule | DEV recall | DEV precision | DEV FPR | FINAL recall | "
             "FINAL precision | FINAL FPR | FINAL recall@1%FPR | live malware |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for cfg in CONFIGS:
        if cfg.key.startswith("R7t"):
            continue
        dpath, fpath = RECALL_DIR / cfg.key / "dev.json", RECALL_DIR / cfg.key / "final.json"
        if not dpath.exists():
            continue
        d = json.loads(dpath.read_text())
        f = json.loads(fpath.read_text()) if fpath.exists() else None
        dev = d.get("dev")
        cells = [cfg.name, d["rule"] or "none reaches 95%"]
        cells += ([f"{pct(dev['recall'])} {ci(dev['recall_ci'])}", f"{pct(dev['precision'])} {ci(dev['precision_ci'])}",
                   f"{100 * dev['fpr']:.2f} {ci([x / 1 for x in dev['fpr_ci']])}"] if dev else ["-", "-", "-"])
        if f:
            fi = f["final"]
            cells += [f"{pct(fi['recall'])} {ci(fi['recall_ci'])}", f"{pct(fi['precision'])} {ci(fi['precision_ci'])}",
                      f"{100 * fi['fpr']:.2f} {ci(fi['fpr_ci'])}", pct(fi["recall@1.00%fpr"]),
                      f"{f['live_mal_caught']}/{f['live_mal_n']} ({f['live_ben_flagged']}/{f['live_ben_n']} benign)"]
        else:
            cells += ["-"] * 5
        lines.append("| " + " | ".join(cells) + " |")
    slices = []
    for key in ("R0", "R7"):
        f = RECALL_DIR / key / "final.json"
        if f.exists():
            fi = json.loads(f.read_text())["final"]
            slices.append(f"| {CONFIG[key].name} | {pct(fi['recall'])} | {pct(fi['recall_payload'])} "
                          f"(n={fi['n_payload']}) | {pct(fi['recall_no_payload'])} (n={fi['n_no_payload']}) | "
                          f"{pct(fi['precision'])} |")
    txt = ("# Recall on never-seen malware families\n\n"
           "Monthly retraining; new-family malware vs ~1,100 test-split benign per month (~12:1). "
           "DEV = 2025-07..12 (choose), FINAL = 2026-01..08 + 247 live PyPI packages (report). "
           "Each config is scored with the rule chosen for it on DEV. FINAL was computed only after "
           "every decision was logged in [`recall_decisions.md`](recall_decisions.md). 95% CIs: "
           "family-cluster bootstrap, 1,000 draws. FPR in %. Recall@1%FPR cuts each month at its "
           "own benign 1% (a ranking measure, no fitted threshold).\n\n" + "\n".join(lines) +
           "\n\n## FINAL by slice\n\n| config | recall | has a payload | payload-less | precision |\n"
           "|---|---|---|---|---|\n" + "\n".join(slices) + "\n")
    (REPORTS / "recall.md").write_text(txt)
    return txt


def recall_cli(argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["dev", "final", "tune", "report"])
    ap.add_argument("configs", nargs="*")
    ap.add_argument("--rule", default="", help="final: the rule chosen on DEV (default: from dev.json)")
    ap.add_argument("--trials", type=int, default=30)
    a = ap.parse_args(argv)
    if a.part == "report":
        print(recall_report())
        return 0
    if a.part == "tune":
        print(tune_recall(CONFIG[a.configs[0]], a.trials))
        return 0
    for key in a.configs:
        cfg = CONFIG[key]
        if a.part == "dev":
            r = run_dev(cfg)
            print(_fmt_dev(r))
            print(pd.DataFrame(r["policies"]).set_index("policy").to_string())
        else:
            dev = json.loads((RECALL_DIR / key / "dev.json").read_text())
            rule = a.rule or dev["rule"] or "soft gate @F0.5 / strict"
            r = run_final(cfg, rule)
            f = r["final"]
            print(f"{cfg.name} [{rule}]: FINAL recall {f['recall']:.4f} {f['recall_ci']} precision "
                  f"{f['precision']:.4f} {f['precision_ci']} FPR {f['fpr']:.4f}; live "
                  f"{r['live_mal_caught']}/{r['live_mal_n']} malware, {r['live_ben_flagged']}/{r['live_ben_n']} benign")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "recall":
        raise SystemExit(recall_cli(sys.argv[2:]))
    raise SystemExit(main())
