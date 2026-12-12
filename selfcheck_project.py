"""Self-check of a project folder (Python for Data Science). It lists objective checks; it never gives a grade.

    python selfcheck_project.py                 # the project in the current folder
    python selfcheck_project.py --run           # also runs the notebook from a fresh kernel (needs nbclient)
    python selfcheck_project.py team1 team2 ... # teacher: several projects, one summary line each

FAIL: a requirement of the brief is not met. WARN: worth a look. INFO: for your information.
"""
import ast
import json
import re
import subprocess
import sys
import tempfile
import shutil
from pathlib import Path

SECTIONS = ["introduction", "quality", "transformation", "analysis", "visualization", "validation", "conclusion"]
ABSOLUTE = re.compile(r"""["'](?:[A-Za-z]:[\\/]|/Users/|/home/|/mnt/|\\\\)""")
PLACEHOLDER = re.compile(r"<[^<>\n]{3,}>")


def _notebook(folder):
    nbs = sorted(p for p in folder.glob("*.ipynb") if not p.name.startswith("."))
    return nbs, (json.loads(nbs[0].read_text(encoding="utf-8")) if nbs else None)


def _cells(nb, kind):
    return ["".join(c.get("source", "")) for c in nb.get("cells", []) if c.get("cell_type") == kind]


def _code_lines(src):
    return [l for l in src.split("\n") if l.strip() and not l.strip().startswith(("#", "%", "!"))]


def _count_asserts(sources):
    n = 0
    for src in sources:
        clean = "\n".join(l for l in src.split("\n") if not l.strip().startswith(("%", "!")))
        try:
            n += sum(isinstance(node, ast.Assert) for node in ast.walk(ast.parse(clean)))
        except SyntaxError:
            n += sum(1 for l in _code_lines(src) if l.strip().startswith("assert "))
    return n


def _ai_statement(nb):
    """The markdown cell of the AI Usage Statement, and whether it has been filled in."""
    for src in _cells(nb, "markdown"):
        if "ai usage statement" in src.lower():
            text = PLACEHOLDER.sub("", src)
            text = re.sub(r"(?im)^\s*(#+.*|[-*]?\s*\*\*[^*]+\*\*\s*:?)\s*$", "", text)       # headings and empty labels
            words = re.findall(r"[A-Za-zÀ-ÿ]{2,}", re.sub(r"\*\*[^*]+\*\*", "", text))
            no_ai = "no ai tool was used" in text.lower()
            return True, (len(words) >= 12 or no_ai)
    return False, False


def check_project(folder, run=False, timeout=900):
    folder = Path(folder)
    R = []
    add = lambda status, label, detail="": R.append((status, label, detail))  # noqa: E731

    # files
    readme = folder / "README.md"
    if not readme.exists():
        add("FAIL", "README.md", "missing")
    else:
        left = PLACEHOLDER.findall(readme.read_text(encoding="utf-8"))
        add("WARN" if left else "OK", "README.md", f"{len(left)} placeholder(s) <...> still to fill" if left else "present, filled")
    req = folder / "requirements.txt"
    if not req.exists():
        add("FAIL", "requirements.txt", "missing: python -m pip freeze > requirements.txt, in the course .venv")
    else:
        pkgs = [l.split("==")[0].strip().lower() for l in req.read_text(encoding="utf-8").splitlines()
                if l.strip() and not l.startswith("#")]
        add("OK" if "pandas" in pkgs else "FAIL", "requirements.txt",
            f"{len(pkgs)} packages" if "pandas" in pkgs else "pandas is not listed")
    nbs, nb = _notebook(folder)
    if not nbs:
        add("FAIL", "notebook", "no .ipynb at the root of the project (next to src/)")
        return R
    add("WARN" if len(nbs) > 1 else "OK", "notebook", ", ".join(p.name for p in nbs) + (": keep one" if len(nbs) > 1 else ""))
    modules = sorted(p for p in (folder / "src").glob("*.py") if p.name != "__init__.py")
    if not (folder / "src" / "__init__.py").exists() or not modules:
        add("FAIL", "src/ modules", "src/__init__.py and at least one module are needed")
    else:
        add("OK", "src/ modules", ", ".join(p.name for p in modules))

    code = _cells(nb, "code")
    allcode = "\n".join(code)
    imported = sorted(set(re.findall(r"^\s*(?:from\s+src(?:\.(\w+))?\s+import|import\s+src\.(\w+))", allcode, re.M)))
    names = sorted({a or b or "src" for a, b in imported})
    add("OK" if names else "FAIL", "module imported", ("from src: " + ", ".join(names)) if names else
        "the notebook imports nothing from src/ (from src.cleaning import ...)")

    # modules import cleanly, from the project root, in a new process
    bad = []
    for p in modules:
        r = subprocess.run([sys.executable, "-c", f"import src.{p.stem}"], cwd=folder, capture_output=True, text=True)
        if r.returncode:
            bad.append(f"src/{p.name}: {(r.stderr.strip().splitlines() or ['error'])[-1]}")
    if modules:
        add("FAIL" if bad else "OK", "modules import", "; ".join(bad) if bad else "every module imports from the project root")

    # relative paths
    hits = [f"notebook: {m.group(0)}" for m in ABSOLUTE.finditer(allcode)]
    for p in modules:
        hits += [f"src/{p.name}: {m.group(0)}" for m in ABSOLUTE.finditer(p.read_text(encoding="utf-8"))]
    add("FAIL" if hits else "OK", "relative paths", ("absolute path: " + ", ".join(hits[:3])) if hits else "no absolute path found")

    n_assert = _count_asserts(code)
    add("OK" if n_assert >= 2 else "FAIL", "validation checks",
        f"{n_assert} assert statement(s) in the notebook" + ("" if n_assert >= 2 else ": at least two expected"))
    found, filled = _ai_statement(nb)
    add("OK" if filled else "FAIL", "AI Usage Statement",
        "found and filled" if filled else ("found, still empty" if found else "no markdown cell titled AI Usage Statement"))
    heads = " ".join(l.lower() for src in _cells(nb, "markdown") for l in src.split("\n") if l.lstrip().startswith("#"))
    miss = [s for s in SECTIONS if s not in heads]
    add("WARN" if miss else "OK", "sections", ("no heading for: " + ", ".join(miss)) if miss else "the seven sections")

    outputs = [o for c in nb.get("cells", []) if c.get("cell_type") == "code" for o in c.get("outputs", [])]
    counts = [c.get("execution_count") for c in nb.get("cells", []) if c.get("cell_type") == "code" and c.get("execution_count")]
    if not counts:
        add("INFO", "saved outputs", "the notebook was saved without outputs: run it, then save")
    else:
        n_fig = sum(1 for o in outputs if "image/png" in o.get("data", {}))
        add("OK" if n_fig >= 4 else "WARN", "charts", f"{n_fig} chart(s) in the saved outputs (at least four expected)")
        ordered = counts == list(range(1, len(counts) + 1))
        add("OK" if ordered else "WARN", "run order", "cells run once, top to bottom" if ordered else
            "cells were run out of order: Restart the kernel, Run All, then save")
        errs = [o.get("ename") for o in outputs if o.get("output_type") == "error"]
        if errs:
            add("FAIL", "saved errors", ", ".join(errs[:3]))

    if run:
        try:
            import nbformat
            from nbclient import NotebookClient
        except ImportError:
            add("INFO", "fresh-kernel run", "not done: python -m pip install nbclient")
        else:
            tmp = Path(tempfile.mkdtemp()) / folder.resolve().name
            shutil.copytree(folder, tmp, ignore=shutil.ignore_patterns(".venv", ".git", "__pycache__"))
            book = nbformat.read(tmp / nbs[0].name, as_version=4)
            try:
                NotebookClient(book, timeout=timeout, resources={"metadata": {"path": str(tmp)}}).execute()
                add("OK", "fresh-kernel run", "the notebook runs top to bottom from a fresh kernel")
            except Exception as exc:                                         # report, never crash
                add("FAIL", "fresh-kernel run", str(exc).strip().splitlines()[-1][:200] if str(exc).strip() else type(exc).__name__)
    return R


def print_report(folder, results):
    print(f"Project: {Path(folder).resolve()}")
    for status, label, detail in results:
        print(f"  {status:<4}  {label:<20} {detail}")
    n = {s: sum(r[0] == s for r in results) for s in ("FAIL", "WARN")}
    print(f"  -> {n['FAIL']} FAIL, {n['WARN']} WARN (a list of checks, not a grade)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    run = "--run" in sys.argv
    folders = [Path(a) for a in args] or [Path(".")]
    worst = 0
    for f in folders:
        res = check_project(f, run=run)
        print_report(f, res)
        worst = max(worst, 1 if any(r[0] == "FAIL" for r in res) else 0)
    if len(folders) > 1:
        print("\nSummary (FAIL / WARN):")
        for f in folders:
            res = check_project(f, run=False)
            print(f"  {f.name:<30} {sum(r[0] == 'FAIL' for r in res)} / {sum(r[0] == 'WARN' for r in res)}")
    sys.exit(worst)
