#!/usr/bin/env python3
"""Measure the hard rules (ml/rules.py) as a layer next to the classifier.

    python ml/eval_rules.py            # scan (cached) + write ml/reports/rules.md

Same protocol as ml/generalize.py: choose on DEV, report on FINAL.
  1. Each check on DEV months (shipped model R7 with its DEV-chosen rule) and on
     the 7,336 dataset benign packages. The checks are not trained, so every
     benign package is fair to count.
  2. Which checks may raise the tier, decided on DEV only (rule in the
     analysis section below). The others are "info".
  3. FINAL months for the chosen set, computed after the decision.
  4. Live PyPI packages. Caveat, also printed in the report: the checks were
     written after reading why the model missed live packages, so the live
     numbers are in-sample. The monthly folds were not read while writing them.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from config import CACHE, DATA, RAW  # noqa: E402

import rules  # noqa: E402

OUT = DATA / "processed" / "rules_flags.parquet"
REPORT = Path(__file__).parent / "reports" / "rules.md"
OSSF_DIR = CACHE / "ossf-malicious-packages" / "osv" / "malicious" / "pypi"
OSSF_NAMES = CACHE / "ossf-malicious-pypi.json"
WORKERS = 6
N_POPULAR = 5000


def reference_lists() -> tuple[list[str], set[str], dict[str, str]]:
    """(popular ranked, known-good, known-malicious name -> earliest report)."""
    from acquire_benign import fetch_top_packages

    top = [rules.norm(p) for p in fetch_top_packages()]
    known_bad: dict[str, str] = {}
    if OSSF_DIR.is_dir():
        for d in OSSF_DIR.iterdir():
            dates = []
            for f in d.glob("*.json"):
                try:
                    rec = json.loads(f.read_text())
                except (OSError, ValueError):
                    continue
                dates.append((rec.get("published") or rec.get("modified") or "9999")[:10])
            known_bad[rules.norm(d.name)] = min(dates) if dates else "9999"
    elif OSSF_NAMES.exists():
        known_bad = {rules.norm(n): "0000" for n in json.loads(OSSF_NAMES.read_text())}
    for idx in ("malicious_index.json", "malregistry_index.json"):
        p = RAW / idx
        if p.exists():
            for r in json.loads(p.read_text()):
                n = rules.norm(r["package"])
                d = (r.get("reported") or "9999")[:10]
                known_bad[n] = min(known_bad.get(n, "9999"), d)
    return top[:N_POPULAR], set(top), known_bad


def jobs() -> pd.DataFrame:
    rows = []
    for idx, kind in (("benign_index.json", "dataset"), ("malicious_index.json", "dataset"),
                      ("malregistry_index.json", "dataset"), ("live_index.json", "live")):
        for r in json.loads((RAW / idx).read_text()):
            rows.append({"package": r["package"], "version": str(r.get("version", "")),
                         "label": int(r["label"]), "kind": kind,
                         "set": r.get("set") or r.get("pool") or r.get("source", ""),
                         "path": str(DATA / r["path"])})
    return pd.DataFrame(rows)


_REF: tuple | None = None


def _init(ref):
    global _REF
    _REF = ref


def _one(i: int, path: str, name: str) -> tuple[int, list[dict]]:
    popular, good, bad = _REF
    try:
        flags = rules.check(Path(path), name, popular, good, set(bad))
    except Exception as exc:  # one odd package must not stop the scan
        print(f"[rules] {name}: {type(exc).__name__}: {exc}", flush=True)
        flags = []
    return i, [f.to_dict() for f in flags]


def scan() -> pd.DataFrame:
    if OUT.exists():
        return pd.read_parquet(OUT)
    ref = reference_lists()
    df = jobs()
    out: list = [None] * len(df)
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init, initargs=(ref,)) as ex:
        futs = [ex.submit(_one, i, r.path, r.package) for i, r in enumerate(df.itertuples())]
        for n, fut in enumerate(as_completed(futs), 1):
            i, flags = fut.result()
            out[i] = json.dumps(flags)
            if n % 1000 == 0:
                print(f"[rules] {n}/{len(df)}", flush=True)
    df["flags"] = out
    df.to_parquet(OUT, index=False)
    return df


# ---- analysis --------------------------------------------------------------------
#
# Decision (made on DEV before FINAL was computed; the set has not changed since):
#  * a check may RAISE the tier only if it adds no benign package on DEV months,
#    fires on <= 0.3% of the 7,336 dataset benign packages, and what it finds is
#    evidence of intent (an exfiltration channel, a dependency reported as
#    malicious) rather than carelessness (a leaked key);
#  * the raising set as a whole must keep pooled DEV precision >= 95%;
#  * every other check is "info": shown, never changes the tier.
#  Raising = exfiltration channels + a dependency reported as malicious.

PRECISION_BAR = 0.95
MAX_BENIGN_RATE = 0.003


def _flags(s: str) -> list[dict]:
    return json.loads(s) if s else []


def fired(flags: list[dict], month: str | None, known_bad: dict[str, str]) -> list[dict]:
    """Drop known-malicious-dependency flags whose report is not before `month`."""
    if month is None:
        return flags
    return [f for f in flags
            if not (f["check"] == "dependency:known-malicious"
                    and known_bad.get(f["evidence"], "9999")[:7] >= month)]


def _raising(flags: list[dict]) -> bool:
    return any(f["severity"] != "info" for f in flags)


def benign_table(df: pd.DataFrame) -> str:
    lines = ["| benign set | n | any flag | raises the tier | info only |", "|---|---|---|---|---|"]
    ben = df[df.label == 0]
    for name, g in [("dataset, popular pool", ben[(ben.kind == "dataset") & (ben.set == "popular")]),
                    ("dataset, obscure pool", ben[(ben.kind == "dataset") & (ben.set != "popular")]),
                    ("live PyPI", ben[ben.kind == "live"])]:
        fl = list(g["flags"].map(_flags))
        anyf, rais = sum(bool(x) for x in fl), sum(_raising(x) for x in fl)
        pct = lambda k: f"{k} ({100 * k / max(len(g), 1):.2f}%)"
        lines.append(f"| {name} | {len(g)} | {pct(anyf)} | {pct(rais)} | {pct(anyf - rais)} |")
    return "\n".join(lines)


class Folds:
    """R7's monthly scores joined to each package's flags."""

    def __init__(self, df: pd.DataFrame, known_bad: dict[str, str]) -> None:
        import generalize as g

        self.g, self.known_bad = g, known_bad
        self.cfg = next(c for c in g.CONFIGS if c.key == "R7")
        self.rule = json.loads((g.RECALL_DIR / "R7" / "final.json").read_text())["rule"]
        feats = g.recall_frame()[["row", "package", "version", "label"]]
        key = df[df.kind == "dataset"].drop_duplicates(["package", "version", "label"])
        feats = feats.merge(key[["package", "version", "label", "flags"]],
                            on=["package", "version", "label"], how="left")
        self.by_row = dict(zip(feats["row"], feats["flags"].fillna("[]")))

    def part(self, part: str):
        s = self.g.config_scores(self.cfg, part).reset_index(drop=True)
        pred = self.g.POLICIES[self.rule](s).to_numpy()
        fl = [fired(_flags(self.by_row.get(r, "[]")), m, self.known_bad)
              for r, m in zip(s["row"], s["month"])]
        return s, pred, fl


def _metrics(y: np.ndarray, p: np.ndarray) -> tuple[float, float, int, int]:
    tp, fp = int((p & y).sum()), int((p & ~y).sum())
    return tp / max(y.sum(), 1), tp / max(tp + fp, 1), tp, fp


INTENT = ("channel:", "dependency:known-malicious")


def per_check(df: pd.DataFrame, folds: Folds) -> tuple[str, set[str]]:
    """DEV per-check table and the checks that meet the raising criterion."""
    s, pred, fl = folds.part("dev")
    y = s["label"].to_numpy() == 1
    resc, added = Counter(), {}
    for i, flags in enumerate(fl):
        if pred[i]:
            continue
        for c in {f["check"] for f in flags}:
            if y[i]:
                resc[c] += 1
            else:
                added.setdefault(c, set()).add(s["row"][i])
    ben = df[(df.kind == "dataset") & (df.label == 0)]["flags"].map(_flags)
    mal = df[(df.kind == "dataset") & (df.label == 1)]["flags"].map(_flags)
    nb = Counter(c for x in ben for c in {f["check"] for f in x})
    nm = Counter(c for x in mal for c in {f["check"] for f in x})
    checks = sorted(set(nb) | set(nm) | set(resc), key=lambda c: (-resc[c], c))
    lines = ["| check | DEV malware rescued | DEV benign packages added | dataset benign (of "
             f"{len(ben)}) | dataset malware (of {len(mal)}) | evidence of intent | may raise |",
             "|---|---|---|---|---|---|---|"]
    passing = set()
    for c in checks:
        intent = c.startswith(INTENT)
        ok = not added.get(c) and nb[c] <= MAX_BENIGN_RATE * len(ben) and intent
        passing |= {c} if ok else set()
        lines.append(f"| `{c}` | {resc[c]} | {len(added.get(c, ()))} | {nb[c]} "
                     f"({100 * nb[c] / len(ben):.2f}%) | {nm[c]} | {'yes' if intent else 'no'} | "
                     f"{'**yes**' if ok else 'no'} |")
    return "\n".join(lines), passing


def set_table(folds: Folds, sets: list[tuple[str, set[str]]], part: str) -> str:
    s, pred, fl = folds.part(part)
    y = s["label"].to_numpy() == 1
    r0, p0, tp0, fp0 = _metrics(y, pred)
    lines = ["| | recall | precision | malware flagged | benign flagged (pooled over months) |",
             "|---|---|---|---|---|",
             f"| model alone (R7) | {100 * r0:.1f}% | {100 * p0:.1f}% | {tp0} of {int(y.sum())} | {fp0} |"]
    for name, checks in sets:
        rf = np.array([any(f["check"] in checks for f in x) for x in fl])
        r, p, tp, fp = _metrics(y, pred | rf)
        lines.append(f"| model + {name} | {100 * r:.1f}% | {100 * p:.1f}% | {tp} of {int(y.sum())} | {fp} |")
    return "\n".join(lines)


def live(df: pd.DataFrame, folds: Folds) -> tuple[str, list[str]]:
    g = folds.g
    sc = pd.read_parquet(g.RECALL_DIR / "R7" / "live.parquet").reset_index(drop=True)
    sc["pred"] = g.POLICIES[folds.rule](sc).to_numpy()
    lv = df[df.kind == "live"][["package", "label", "flags"]]
    m = sc.merge(lv, on=["package", "label"], how="left")
    fl = m["flags"].fillna("[]").map(_flags)
    m["raise"], m["any"] = fl.map(_raising), fl.map(bool)
    mal, ben = m[m.label == 1], m[m.label == 0]
    row = lambda col: (f"{int((mal.pred | mal[col]).sum())} of {len(mal)} | "
                       f"{int((ben.pred | ben[col]).sum())} of {len(ben)}")
    lines = ["| | live malware flagged | live benign flagged |", "|---|---|---|",
             f"| model alone (R7) | {int(mal.pred.sum())} of {len(mal)} | {int(ben.pred.sum())} of {len(ben)} |",
             f"| model + raising checks (shipped) | {row('raise')} |",
             f"| model + every check, info included | {row('any')} |"]
    notes = []
    for (_, r), flags in zip(m.iterrows(), fl):
        for f in flags:
            who = "malware" if r["label"] == 1 else "**benign**"
            model = "model also flags" if r["pred"] else "model misses"
            notes.append(f"{who} `{r['package']}` ({model}; {f['severity']}): {f['message']}")
    return "\n".join(lines), notes


def main() -> None:
    df = scan()
    _, _, known_bad = reference_lists()
    folds = Folds(df, known_bad)
    shipped = {f["check"] for x in df["flags"].map(_flags) for f in x if f["severity"] != "info"} \
        | {"channel:Slack webhook", "dependency:known-malicious"}
    check_table, passing = per_check(df, folds)
    candidates = [("raising checks (shipped)", shipped),
                  ("raising checks + shadowing (rejected)", shipped | {"shadowing"}),
                  ("every check (for reference)", {f["check"] for x in df["flags"].map(_flags) for f in x})]
    ltable, lnotes = live(df, folds)
    ben_ex = [f"`{r['package']}` ({r['set']}; {f['severity']}): {f['message']}"
              for _, r in df[df.label == 0].iterrows() for f in _flags(r["flags"])]

    md = [
        "# Red flags: hard rules next to the classifier",
        "",
        "Generated by `ml/eval_rules.py`; the checks are in `ml/rules.py`. The classifier and its "
        "evaluation (`recall.md`) are unchanged. A check either **raises** a clean verdict to "
        "*suspicious* or is **info** (shown to the user and the LLM, never changing the tier). "
        "Nothing lowers a verdict.",
        "",
        "**Caveat.** The checks were written after reading the OSSF reports of the live packages "
        "the model missed, so the live numbers (section 4) are in-sample. Which checks may raise "
        "the tier was decided on DEV months and the dataset benign packages only (sections 1-2); "
        "FINAL months (section 3) were computed after that decision.",
        "",
        "## Decision rule (fixed before FINAL)",
        "",
        "- A check may raise the tier only if it adds no benign package on DEV months, fires on "
        f"at most {100 * MAX_BENIGN_RATE:.1f}% of the dataset benign packages, and what it finds "
        "is evidence of intent (an exfiltration channel, a dependency reported as malicious) "
        "rather than carelessness (a leaked API key, which honest projects also ship).",
        f"- The raising set as a whole must keep pooled DEV precision at or above "
        f"{100 * PRECISION_BAR:.0f}%.",
        "- A dependency counts as reported-malicious only if it was reported before the month "
        "under test.",
        "- Disclosure: the first draft of this report stated the per-check test as \"rescues "
        "more malware than it adds benign packages\", which did not match the set actually "
        "chosen on DEV (checks with no DEV effect either way were chosen by what they find). "
        "The wording was corrected after FINAL was computed; the chosen set was not changed.",
        "",
        "## 1. Each check on DEV months (2025-07..12) and on the dataset",
        "",
        check_table,
        "",
        f"Checks that may raise the tier: {', '.join(f'`{c}`' for c in sorted(passing)) or 'none'}.",
        "",
        "## 2. Candidate sets on DEV months",
        "",
        set_table(folds, candidates, "dev"),
        "",
        "Shadowing rescues 5 DEV malware for 1 benign package and takes pooled DEV precision "
        "below 95%, so it is info. Shipped as raising: exfiltration channels (Discord/Slack "
        "webhook, Telegram bot token) and a dependency reported as malicious. Typosquat, "
        "lookalike dependencies, credentials and shadowing are info.",
        "",
        "## 3. FINAL months (2026-01..08), computed after the decision",
        "",
        set_table(folds, candidates, "final"),
        "",
        "## 4. Live PyPI packages (in-sample for the checks)",
        "",
        ltable,
        "",
        *[f"- {n}" for n in lnotes],
        "",
        "## 5. False alarms on benign packages",
        "",
        benign_table(df),
        "",
        "## Appendix: every benign package a check fires on",
        "",
        *[f"- {e}" for e in ben_ex[:250]],
        *([f"- ... and {len(ben_ex) - 250} more"] if len(ben_ex) > 250 else []),
        "",
    ]
    REPORT.write_text("\n".join(md))
    print("\n".join(md[:80]))


if __name__ == "__main__":
    main()
