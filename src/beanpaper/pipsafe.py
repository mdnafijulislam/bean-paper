"""Install a package without changing anything already installed.

Kaggle images ship a matched numpy/scipy/scikit-learn set. A plain ``pip install``
can upgrade one of them on disk and break the others (e.g. numpy 2.5 with an older
scipy gives ``cannot import name '_slice' from 'numpy._core.umath'``). Here every
installed distribution is pinned through a pip constraints file, so pip may only
add new packages; if that is impossible it fails instead of upgrading.
Standard library only, so it is safe to import before numpy.
"""
from __future__ import annotations

import importlib.metadata as md
import re
import subprocess
import sys
import tempfile

_VALID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+!-]*$")


def installed() -> dict[str, str]:
    """{normalised name: version} of every installed distribution."""
    out = {}
    for d in md.distributions():
        name, ver = d.metadata["Name"], d.version
        if name and ver and _VALID.match(ver):
            out[re.sub(r"[-_.]+", "-", name).lower()] = ver
    return out


def constraints_text(pins: dict[str, str]) -> str:
    return "".join(f"{n}=={v}\n" for n, v in sorted(pins.items()))


def install(*packages: str, guard=("numpy", "scipy", "scikit-learn", "pandas", "torch")) -> None:
    """pip install ``packages`` with every installed distribution pinned.

    Raises RuntimeError if any guarded package version changed afterwards.
    """
    before = installed()
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(constraints_text(before))
        cfile = f.name
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input",
                    "-c", cfile, *packages], check=True)
    after = installed()
    changed = {n: (before[n], after.get(n)) for n in before if after.get(n) != before[n]}
    bad = {n: v for n, v in changed.items() if n in guard}
    if changed:
        print("pip changed:", changed)
    if bad:
        raise RuntimeError(f"pip changed guarded packages: {bad}")
    added = sorted(set(after) - set(before))
    print("pip added:", added or "nothing")
