"""Course checks for your project (session 10). They never grade: they say what to fix.

    from checks import check_project_function, project_status
    check_project_function(my_function, raw_table)     # one of YOUR functions of src/, on YOUR data
    project_status()                                   # the files of the project, read from disk (save the notebook first)

No value of any dataset is written here: every check is computed from the function and the table you pass.
"""
import importlib
import types
from pathlib import Path

import pandas as pd


def _data_globals(fn):
    """Module variables a function reads that are data (not modules, functions, classes or UPPER_CASE constants)."""
    names, codes = set(), [fn.__code__]
    while codes:
        code = codes.pop()
        names |= set(code.co_names)
        codes += [c for c in code.co_consts if isinstance(c, types.CodeType)]
    g = fn.__globals__
    return sorted(n for n in names if n in g and not n.startswith("_") and not n.isupper() and not callable(g[n])
                  and not isinstance(g[n], types.ModuleType))


def _same_code(a, b):
    return (a.co_code, a.co_names, repr(a.co_consts)) == (b.co_code, b.co_names, repr(b.co_consts))


def check_project_function(fn, *args):
    """One function of your project: it lives in src/, re-imports, returns a DataFrame, leaves its inputs unchanged,
    gives the same result twice and reads no data outside its arguments."""
    name = getattr(fn, "__name__", repr(fn))
    module = getattr(fn, "__module__", "")
    assert callable(fn), f"{name} is not a function"
    assert module.startswith("src."), (f"{name} is defined in the notebook ({module}): move it to a file of src/, "
                                       f"for example src/cleaning.py, save, then import it: from src.cleaning import {name}")
    mod = importlib.import_module(module)
    path = Path(mod.__file__)
    fresh = {"__name__": module + "_fresh", "__package__": module.rpartition(".")[0], "__file__": str(path)}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), fresh)    # the saved file, never a cached copy
    saved = fresh.get(name)
    assert saved is not None, f"{path.name} defines no {name}: save the file (Ctrl+S)"
    assert _same_code(fn.__code__, saved.__code__), (f"{path.name} changed after it was imported: the notebook still runs "
                                                     "the old code. Add %load_ext autoreload and %autoreload 2 to the "
                                                     "first cell, or Restart the kernel and Run All")
    read = _data_globals(fn)
    assert not read, f"{name} reads {', '.join(read)}, defined outside the function: pass it as an argument"
    assert args, "pass the function's inputs too: check_project_function(my_function, my_table)"
    before = [a.copy() if isinstance(a, (pd.DataFrame, pd.Series)) else a for a in args]
    try:
        out = fn(*args)
    except NameError as err:
        raise AssertionError(f"{name} uses {err.name}, which its module does not define: a function in src/ sees only its "
                             "arguments and what its module imports") from None
    for i, (a, b) in enumerate(zip(args, before), 1):
        if isinstance(a, pd.DataFrame):
            try:
                pd.testing.assert_frame_equal(a, b)
            except AssertionError:
                raise AssertionError(f"{name} changed the DataFrame it received (argument {i}): start with df = df.copy(), "
                                     "and never use inplace=True on it") from None
    assert out is not None, f"{name} returns None: end it with return"
    assert isinstance(out, pd.DataFrame), f"{name} returns a {type(out).__name__}; the course checks expect a DataFrame"
    again = fn(*[b.copy() if isinstance(b, (pd.DataFrame, pd.Series)) else b for b in before])
    try:
        pd.testing.assert_frame_equal(out, again)
    except AssertionError:
        raise AssertionError(f"{name} gives two different results on the same input: does it use random numbers, the "
                             "current date, or a variable that changes?") from None
    print(f"OK: {name} lives in src/{path.name}, returns a DataFrame {out.shape}, leaves its input unchanged, "
          "gives the same result twice and reads no data outside its arguments.")
    return out


def project_status(path="."):
    """The objective checks of selfcheck_project.py, without running the notebook. The notebook is read from disk:
    save it (Ctrl+S) before running this cell."""
    import selfcheck_project as sc

    results = sc.check_project(Path(path), run=False)
    sc.print_report(Path(path), results)
    needed = {"module imported", "validation checks", "AI Usage Statement"}
    failed = [label for status, label, _ in results if status == "FAIL" and label in needed]
    assert not failed, "session 10 is not finished yet: " + ", ".join(failed) + " (see the list above; save the notebook first)"
    print("OK: one module of src/ imported by the notebook, at least two validation checks, AI Usage Statement started.")
