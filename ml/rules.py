"""Hard rules: red flags that sit outside the classifier.

The classifier learns from its training malware, which is mostly payload
malware (download-and-run, credential theft, reverse shells). Live PyPI malware
that has so far escaped removal is often something else, and the model cannot
learn a signal its training data barely contains. Reading the OSSF reports of
the live packages the model missed (ml/reports/rules.md) showed four patterns:

  dependency   the package declares a dependency that is a known-malicious
               package, or a lookalike of a popular one (`httpxyz` for `httpx`,
               `transformers4576` for `transformers`). The payload lives in the
               dependency, so the package itself looks clean.
  credential   it ships a live-looking API credential or an exfiltration
               channel (PyPI/GitHub/cloud tokens, Discord webhooks, Telegram
               bot tokens): a leaked secret or a stolen key being abused.
  shadowing    it installs a top-level module named after a different, popular
               project (`enhancer` installing `safety`), so `import safety`
               runs this code instead.
  typosquat    its own name is one edit away from a popular project
               (`sklern` for `sklearn`).

Each check has its own false-alarm rate, measured on the benign packages by
ml/eval_rules.py. Only the checks that passed on DEV months and benign
packages (ml/reports/rules.md) may raise a verdict, and only to "suspicious":
an exfiltration channel (Discord/Slack webhook, Telegram bot token) and a
dependency on a package reported as malicious. Every other check is "info":
shown to the user and the LLM, never changing the tier. Nothing lowers a
verdict. The classifier's own evaluation is untouched.

Everything here reads files as text. Nothing is imported or executed.
"""

from __future__ import annotations

import ast
import re
import warnings
import sys
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from features import _edit_distance_within  # noqa: E402

MAX_DEPTH = 4                  # sdist root/<name-version>/src/<pkg>/... is depth 4
MAX_TEXT_BYTES = 1_000_000     # credential scan: files above this are skipped
MAX_TEXT_FILES = 3_000
MIN_SQUAT_LEN = 5              # short names are one edit from everything
TOP_FOR_DEPS = 2000            # edit-distance lookalikes of a dependency: against the top 2,000
TOP_FOR_AFFIX = 500            # "popular name + suffix" lookalikes: only the top 500
# Typosquat and shadowing compare against the whole `popular_ranked` list (the
# callers pass the top 5,000: sklearn ranks ~3,700, safety ~2,000).
SKIP_DIRS = {".git", "node_modules", "site-packages", "__pycache__", ".tox", ".venv", "venv"}
BINARY_EXT = {".so", ".pyd", ".dll", ".dylib", ".exe", ".whl", ".zip", ".gz", ".tar", ".bz2",
              ".xz", ".7z", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".woff", ".woff2",
              ".ttf", ".otf", ".mp3", ".mp4", ".wav", ".pyc", ".npy", ".npz", ".pkl", ".bin",
              ".onnx", ".pt", ".h5", ".parquet", ".db", ".sqlite", ".jar", ".class", ".o", ".a"}

# Top-level names any project may ship without claiming someone else's import.
GENERIC_MODULES = {
    "test", "tests", "testing", "doc", "docs", "example", "examples", "src", "lib", "libs",
    "util", "utils", "utilities", "helpers", "common", "core", "scripts", "script", "bin",
    "tools", "build", "dist", "setup", "conftest", "demo", "demos", "benchmark", "benchmarks",
    "data", "config", "configs", "settings", "app", "apps", "main", "api", "client", "server",
    "cli", "models", "model", "version", "_version", "package", "plugins", "plugin", "contrib",
    "extras", "vendor", "_vendor", "resources", "assets", "static", "templates", "web", "ui",
    "base", "types", "typing", "notebooks", "samples", "sample", "fixtures", "test_utils",
}
# Namespace roots that many unrelated projects legitimately share.
NAMESPACE_ROOTS = {"google", "azure", "backports", "jaraco", "zope", "sphinxcontrib", "oslo",
                   "plone", "collective", "ckanext", "flaskext", "odoo", "openerp", "airflow",
                   "dagster", "opentelemetry", "aws_cdk", "pulumi", "mypy_extensions", "nvidia",
                   "ruamel", "pyobjc", "tensorflow_addons", "ansible_collections"}

# High-precision credential formats. A bare "password = ..." is not a finding.
CREDENTIALS: dict[str, re.Pattern] = {
    "PyPI API token": re.compile(r"pypi-AgEIcHlwaS5vcmc[A-Za-z0-9_-]{50,}"),
    "GitHub token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{80,})\b"),
    "AWS access key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "Google API key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    "OpenAI API key": re.compile(r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}T3BlbkFJ[A-Za-z0-9_-]{20,}"),
    "Anthropic API key": re.compile(r"\bsk-ant-(?:api|admin)\d\d-[A-Za-z0-9_-]{80,}"),
    "Groq API key": re.compile(r"\bgsk_[A-Za-z0-9]{48,}\b"),
    "Slack token": re.compile(r"\bxox[baprs]-\d{8,}-[0-9A-Za-z-]{10,}"),
    "Stripe secret key": re.compile(r"\b[sr]k_live_[0-9A-Za-z]{24,}\b"),
}
EXFIL_CHANNELS: dict[str, re.Pattern] = {
    "Discord webhook": re.compile(r"discord(?:app)?\.com/api/webhooks/\d{17,20}/[A-Za-z0-9_-]{60,}"),
    "Telegram bot token": re.compile(r"\b\d{8,10}:AA[A-Za-z0-9_-]{33}\b"),
    "Slack webhook": re.compile(r"hooks\.slack\.com/services/T[0-9A-Z]{8,}/B[0-9A-Z]{8,}/[A-Za-z0-9]{20,}"),
}
PLACEHOLDER = re.compile(r"EXAMPLE|example|XXXX|xxxx|0123456789|1234567890|abcdefgh|ABCDEFGH|"
                         r"your|YOUR|dummy|DUMMY|fake|FAKE|test|TEST|<|\*{3}")

_REQ_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def safe(text: str, n: int = 80) -> str:
    """Names and paths come from untrusted packages and end up in an LLM
    prompt: keep only characters a name or a path needs."""
    return re.sub(r"[^\w./-]", "", text or "")[:n]


@dataclass
class Flag:
    rule: str             # dependency | credential | shadowing | typosquat
    severity: str         # "suspicious": raises the tier to at least that; "info": shown only
    message: str          # one line for a person
    evidence: str         # the name or file it is about (never a secret's value)
    check: str = ""       # which check, finer than `rule`: e.g. "channel:Discord webhook"

    def to_dict(self) -> dict:
        return asdict(self)


def norm(name: str) -> str:
    """PEP 503 normalised project name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _walk(root: Path, max_depth: int = MAX_DEPTH):
    """Files under `root` up to `max_depth`, skipping vendored/tooling dirs."""
    stack = [(root, 0)]
    while stack:
        d, depth = stack.pop()
        try:
            entries = sorted(d.iterdir())
        except OSError:
            continue
        for p in entries:
            if p.is_symlink():
                continue
            if p.is_dir():
                if depth < max_depth and p.name not in SKIP_DIRS:
                    stack.append((p, depth + 1))
            elif p.is_file():
                yield p, depth


def _read(path: Path, limit: int = MAX_TEXT_BYTES) -> str | None:
    try:
        if path.stat().st_size > limit:
            return None
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _parse(text: str) -> ast.Module | None:
    """Parse untrusted source quietly (bad escapes in it are not our warnings)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


# ---- declared dependencies -----------------------------------------------------

def _req_names(lines) -> set[str]:
    out = set()
    for line in lines:
        line = line.strip()
        if not line or line[0] in "#-[" or "://" in line.split(";")[0].split("@")[0]:
            continue
        m = _REQ_NAME.match(line)
        if m:
            out.add(norm(m.group(1)))
    return out


def _setup_py_requires(text: str) -> set[str]:
    """install_requires / setup_requires / extras_require literals in setup.py.
    Module-level list assignments referenced by name are followed one step."""
    tree = _parse(text)
    if tree is None:
        return set()
    lists: dict[str, list[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, (ast.List, ast.Tuple)):
            vals = [e.value for e in node.value.elts
                    if isinstance(e, ast.Constant) and isinstance(e.value, str)]
            for t in node.targets:
                if isinstance(t, ast.Name):
                    lists[t.id] = vals

    def strings(v: ast.AST) -> list[str]:
        if isinstance(v, (ast.List, ast.Tuple, ast.Set)):
            return [e.value for e in v.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
        if isinstance(v, ast.Name):
            return lists.get(v.id, [])
        if isinstance(v, ast.Dict):
            return [s for val in v.values for s in strings(val)]
        return []

    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg in ("install_requires", "setup_requires", "extras_require", "tests_require"):
                    found += strings(kw.value)
    return _req_names(found)


def declared_dependencies(root: Path) -> set[str]:
    """Names the package asks pip to install, from every metadata format an
    sdist may carry. Read as text; setup.py is parsed, never run."""
    deps: set[str] = set()
    for path, depth in _walk(root, 3):
        name = path.name
        if name in ("PKG-INFO", "METADATA"):
            text = _read(path) or ""
            deps |= _req_names(line.split(":", 1)[1] for line in text.splitlines()
                               if line.startswith("Requires-Dist:"))
        elif name == "requires.txt" and path.parent.name.endswith(".egg-info"):
            deps |= _req_names((_read(path) or "").splitlines())
        elif name == "pyproject.toml":
            try:
                data = tomllib.loads(_read(path) or "")
            except (tomllib.TOMLDecodeError, ValueError):
                continue
            proj = data.get("project", {}) or {}
            deps |= _req_names(proj.get("dependencies", []) or [])
            for extra in (proj.get("optional-dependencies", {}) or {}).values():
                deps |= _req_names(extra or [])
            deps |= _req_names(data.get("build-system", {}).get("requires", []) or [])
            poetry = data.get("tool", {}).get("poetry", {}) or {}
            deps |= {norm(k) for k in (poetry.get("dependencies", {}) or {}) if k.lower() != "python"}
        elif name == "setup.py" and depth <= 2:
            deps |= _setup_py_requires(_read(path) or "")
        elif name == "requirements.txt" and depth <= 2:
            deps |= _req_names((_read(path) or "").splitlines())
    return deps


def lookalike_of(name: str, popular_ranked: list[str], known_good: set[str]) -> str | None:
    """The popular project `name` imitates, or None. `name` is normalised.

    A lookalike is not itself a known project and is either within edit
    distance 2 of a popular one (1 for names under 8 characters) or a popular
    name with digits glued on (`transformers4576`)."""
    if name in known_good or len(name) < MIN_SQUAT_LEN:
        return None
    # a top project with digits or a couple of letters glued on: transformers4576, httpxyz
    for p in popular_ranked[:TOP_FOR_AFFIX]:
        if len(p) >= MIN_SQUAT_LEN and name.startswith(p) and \
                re.fullmatch(r"-?\d{2,}|[a-z]{1,3}", name[len(p):]):
            return p
    limit = 2 if len(name) >= 8 else 1
    for p in popular_ranked[:TOP_FOR_DEPS]:
        if len(p) >= MIN_SQUAT_LEN and _edit_distance_within(name, p, limit) <= limit:
            return p
    return None


def check_dependencies(root: Path, own: str, popular_ranked: list[str], known_good: set[str],
                       known_malicious: set[str]) -> list[Flag]:
    flags = []
    for dep in sorted(declared_dependencies(root)):
        if dep == own:
            continue
        if dep in known_malicious and dep not in known_good:
            flags.append(Flag("dependency", "suspicious",
                              f"depends on '{dep}', a package reported as malicious", dep,
                              "dependency:known-malicious"))
            continue
        target = lookalike_of(dep, popular_ranked, known_good)
        if target:
            flags.append(Flag("dependency", "info",
                              f"depends on '{dep}', a lookalike of the popular '{target}'", dep,
                              "dependency:lookalike"))
    return flags


# ---- credentials and exfiltration channels -------------------------------------

def check_credentials(root: Path) -> list[Flag]:
    """One flag per kind of credential, naming the first file it is in."""
    seen: dict[str, str] = {}
    n = 0
    for path, _ in _walk(root, 8):
        if path.suffix.lower() in BINARY_EXT:
            continue
        n += 1
        if n > MAX_TEXT_FILES:
            break
        text = _read(path)
        if not text:
            continue
        for kinds in (CREDENTIALS, EXFIL_CHANNELS):
            for kind, pat in kinds.items():
                if kind in seen:
                    continue
                for m in pat.finditer(text):
                    if not PLACEHOLDER.search(m.group(0)):
                        seen[kind] = safe(str(path.relative_to(root)))
                        break
    flags = []
    for kind, where in seen.items():
        if kind in EXFIL_CHANNELS:
            msg = f"hardcodes a {kind}, a common channel for sending stolen data"
            sev = "suspicious"
        else:
            msg = f"ships a live-looking {kind}: a leaked secret or a stolen key being used"
            sev = "info"   # also in ~0.4% of benign packages (rules.md)
        check = ("channel:" if kind in EXFIL_CHANNELS else "credential:") + kind
        flags.append(Flag("credential", sev, f"{msg} (in {where})", where, check))
    return flags


# ---- top-level module shadowing ------------------------------------------------

def _setup_py_modules(text: str) -> set[str]:
    tree = _parse(text)
    if tree is None:
        return set()
    out = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for kw in node.keywords:
            if kw.arg in ("packages", "py_modules", "namespace_packages") and \
                    isinstance(kw.value, (ast.List, ast.Tuple)):
                out |= {e.value.split(".")[0] for e in kw.value.elts
                        if isinstance(e, ast.Constant) and isinstance(e.value, str)}
        fn = node.func
        fname = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
        if fname in ("find_packages", "find_namespace_packages"):
            for kw in node.keywords:
                if kw.arg == "include" and isinstance(kw.value, (ast.List, ast.Tuple)):
                    out |= {e.value.split(".")[0] for e in kw.value.elts
                            if isinstance(e, ast.Constant) and isinstance(e.value, str)
                            and e.value.split(".")[0] not in ("*", "")}
    return out


def top_level_modules(root: Path) -> set[str]:
    """Import names the package installs, as declared or as laid out on disk."""
    mods: set[str] = set()
    for path, depth in _walk(root, 3):
        if path.name == "top_level.txt" and path.parent.name.endswith(".egg-info"):
            mods |= {ln.strip() for ln in (_read(path) or "").splitlines() if ln.strip()}
        elif path.name == "setup.py" and depth <= 2:
            mods |= _setup_py_modules(_read(path) or "")
        elif path.name == "__init__.py" and depth <= 3:
            pkg = path.parent
            parent = pkg.parent
            # a package directory sitting at the project root or under src/
            if parent.name == "src" or (parent / "setup.py").exists() or \
                    (parent / "pyproject.toml").exists() or (parent / "PKG-INFO").exists():
                mods.add(pkg.name)
    return {m.lower().replace("-", "_") for m in mods if re.fullmatch(r"[A-Za-z_][\w-]{0,60}", m)}


def check_shadowing(root: Path, own: str, popular_ranked: list[str], known_good: set[str]) -> list[Flag]:
    if own in known_good:
        return []
    own_mod = own.replace("-", "_")
    popular_mods = {p.replace("-", "_"): p for p in popular_ranked}
    flags = []
    for mod in sorted(top_level_modules(root)):
        if mod in GENERIC_MODULES or mod in NAMESPACE_ROOTS or mod.startswith("_"):
            continue
        if mod == own_mod or own_mod.startswith(mod + "_") or own_mod.endswith("_" + mod):
            continue
        if mod in popular_mods and len(mod) >= 4:
            flags.append(Flag("shadowing", "info",
                              f"installs a top-level module '{mod}', the import name of the "
                              f"popular '{popular_mods[mod]}', so `import {mod}` would run this code",
                              mod, "shadowing"))
    return flags


# ---- typosquatted name ---------------------------------------------------------

def check_typosquat(own: str, popular_ranked: list[str], known_good: set[str]) -> list[Flag]:
    if own in known_good or len(own) < MIN_SQUAT_LEN:
        return []
    for p in popular_ranked:
        if len(p) >= MIN_SQUAT_LEN and _edit_distance_within(own, p, 1) <= 1:
            return [Flag("typosquat", "info",
                         f"its name is one edit away from the popular '{p}'", p, "typosquat")]
    return []


# ---- all together ----------------------------------------------------------------

def check(root: Path, name: str, popular_ranked: list[str], known_good: set[str],
          known_malicious: set[str]) -> list[Flag]:
    """Every rule, on an unpacked package. `popular_ranked`: most-downloaded
    first, normalised (the reference list for lookalikes). `known_good`: a
    wider set of real, established projects that are never called lookalikes."""
    own = norm(name)
    flags = (check_dependencies(root, own, popular_ranked, known_good, known_malicious)
             + check_credentials(root)
             + check_shadowing(root, own, popular_ranked, known_good)
             + check_typosquat(own, popular_ranked, known_good))
    for f in flags:
        f.evidence = safe(f.evidence)
    return flags


def raises(flags: list[dict]) -> bool:
    """Whether any flag may raise the tier (to suspicious)."""
    return any(f["severity"] != "info" for f in flags)
