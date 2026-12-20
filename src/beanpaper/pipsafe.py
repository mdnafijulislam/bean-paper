"""Install a package without letting pip touch anything already installed.

Kaggle images ship a matched numpy/scipy/pandas/scikit-learn/torch set, and some
of them also carry stale duplicate metadata (e.g. an old ``numpy-1.26.4.dist-info``
further down ``sys.path``). So no resolver is used at all: each package is
installed with ``pip --no-deps``, and a dependency is installed (again with
``--no-deps``) only if it cannot be imported. pip therefore never changes an
existing package. Versions are read with ``importlib.metadata.version``, which
reports the copy Python actually imports.
Standard library only, so it is safe to import before numpy.
"""
from __future__ import annotations

import importlib
import importlib.metadata as md
import importlib.util
import subprocess
import sys

GUARD = ("numpy", "scipy", "pandas", "scikit-learn", "torch", "pillow")

# pip name -> (import name, its runtime deps as (pip name, import name)); deps that
# the package can run without are left out.
KNOWN = {
    "onnxruntime": ("onnxruntime", [("flatbuffers", "flatbuffers"), ("packaging", "packaging"),
                                    ("protobuf", "google.protobuf")]),
}


def _version(dist: str):
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


def _importable(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def _pip_no_deps(*pkgs: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input",
                    "--no-deps", *pkgs], check=True)


def install(package: str) -> None:
    """Install ``package`` (a key of KNOWN) and only its missing deps, all --no-deps.

    Raises RuntimeError if any guarded package's version changed afterwards.
    """
    mod, deps = KNOWN[package]
    before = {g: _version(g) for g in GUARD}
    added = []
    if not _importable(mod):
        _pip_no_deps(package)
        added.append(package)
    for pip_name, imp in deps:
        if not _importable(imp):
            _pip_no_deps(pip_name)
            added.append(pip_name)
    importlib.invalidate_caches()
    after = {g: _version(g) for g in GUARD}
    if after != before:
        raise RuntimeError(f"installed packages changed: {before} -> {after}")
    print("pip added:", added or "nothing", "| unchanged:",
          {k: v for k, v in after.items() if v})
