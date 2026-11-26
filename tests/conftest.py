"""Shared-state guard: no test may leave the process different from how it
found it.

A test that sets a module-level switch (`RO.BIND_EDGE = False`, a numba
thread count, an environment variable) and does not restore it hands the
next test a different system, so a file passes alone and fails in a batch,
or fails in one order only (infra_flaky_tests, 2026-11-02). This fixture
snapshots every simple module-level setting of the project's packages, the
environment, numba's and torch's thread and determinism settings, and
fails the test that changed one -- after putting it back, so one leak is
reported once, at its cause, and does not spoil the tests after it.
"""

from __future__ import annotations

import os
import sys

import pytest

# Pin numba's thread count to its own default before any test is run. Experiment code says
# `os.environ.setdefault("NUMBA_NUM_THREADS", "1")` in its entry points (test_m2_physics_multisight.py::
# test_the_reduction_bar_on_hand_built_counts runs one); with the variable unset that left it at 1 while numba's
# pool had started at the machine's count, and the next compile of a new jitted function died with "Cannot set
# NUMBA_NUM_THREADS to a different value" (21 tests of test_phys3_3d*, test_sim3d_track, test_map3d_render in
# the serial suite, 2026-11-02). A set variable makes those setdefaults no-ops.
os.environ.setdefault("NUMBA_NUM_THREADS", str(len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                                               else (os.cpu_count() or 1)))

_SIMPLE = (bool, int, float, str, type(None), tuple)
_PACKAGES = ("percept", "experiments")
# set by pytest itself, or by libraries (a first import prepends to PATH) and the project's modules once when first imported (thread caps,
# torch's inductor cache, cv2's Qt paths, the renderer's Vulkan driver pinned on Linux at its first use)
_ENV_IGNORED = {"PYTEST_CURRENT_TEST", "PATH", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "TORCHINDUCTOR_CACHE_DIR", "LD_LIBRARY_PATH", "QT_QPA_FONTDIR",
                "QT_QPA_PLATFORM_PLUGIN_PATH", "KMP_DUPLICATE_LIB_OK", "KMP_INIT_AT_FORK", "SAPIEN_PACKAGE_PATH",
                "VK_DRIVER_FILES", "VK_ICD_FILENAMES"}
# values a module works out once, on first use, and keeps: filled from None they are a cache, not a setting left changed
# (the renderer's identity: PHYS-1's check of 7 Nov 2026 had its first rendered test in each process fail on it)
_CACHES = {("percept.sim3d.render", "_IDENTITY")}


def _env():
    return {k: v for k, v in os.environ.items() if k not in _ENV_IGNORED}


def _modules():
    return [(n, m) for n, m in list(sys.modules.items())
            if m is not None and n.split(".")[0] in _PACKAGES and hasattr(m, "__dict__")]


def _snapshot():
    snap = {}
    for n, m in _modules():
        for k, v in list(vars(m).items()):
            if k.startswith("__") or not isinstance(v, _SIMPLE):
                continue
            if isinstance(v, tuple) and not all(isinstance(x, _SIMPLE[:-1]) for x in v):
                continue
            snap[(n, k)] = v
    return snap


def _runtime():
    out = {}
    nb = sys.modules.get("numba")
    if nb is not None:
        out["numba threads"] = nb.get_num_threads()
    torch = sys.modules.get("torch")
    if torch is not None:
        out["torch threads"] = torch.get_num_threads()
        out["torch deterministic"] = torch.are_deterministic_algorithms_enabled()
    return out


@pytest.fixture(autouse=True)
def _no_leaked_state(request):
    before, env, run = _snapshot(), _env(), _runtime()
    yield
    leaks = []
    for n, m in _modules():
        for k, v in list(vars(m).items()):
            if (n, k) in _CACHES and before.get((n, k)) is None:
                continue
            if (n, k) in before and not (v is before[(n, k)] or v == before[(n, k)]) \
                    and isinstance(v, _SIMPLE):
                leaks.append(f"{n}.{k}: {before[(n, k)]!r} -> {v!r}")
                setattr(m, k, before[(n, k)])
    now_env = _env()
    if now_env != env:
        leaks.append("os.environ changed: " + ", ".join(sorted(
            k for k in set(now_env) | set(env) if now_env.get(k) != env.get(k))))
        for k in set(now_env) - set(env):
            del os.environ[k]
        os.environ.update(env)
    now = _runtime()
    for k, v in run.items():
        if now.get(k) != v:
            leaks.append(f"{k}: {v!r} -> {now.get(k)!r}")
            nb, torch = sys.modules.get("numba"), sys.modules.get("torch")
            if k == "numba threads":
                nb.set_num_threads(v)
            elif k == "torch threads":
                torch.set_num_threads(v)
            else:
                torch.use_deterministic_algorithms(v)
    if leaks:
        pytest.fail("this test left shared state changed (restore it in a finally/fixture): " + "; ".join(leaks),
                    pytrace=False)


@pytest.fixture
def threads_kept():
    """For a test that runs code which caps torch's or numba's threads for its process (a worker's `encoder()`,
    a driver's `_replicate`): puts both back afterwards, so the guard above has nothing to report."""
    torch, nb = sys.modules.get("torch"), sys.modules.get("numba")
    t = torch.get_num_threads() if torch is not None else None
    n = nb.get_num_threads() if nb is not None else None
    yield
    torch, nb = sys.modules.get("torch"), sys.modules.get("numba")
    if t is not None and torch is not None:
        torch.set_num_threads(t)
    if n is not None and nb is not None:
        nb.set_num_threads(n)
