"""Auditor probe: resolve() / numerical_identity() thread-pool consistency.

Synthetic environments are injected by replacing runtime_environment(); the
`reason` string reports exactly which gate rejected, so the environment
predicate can be exercised without a qualifying host.
"""
import copy
import json
import os
import sys

import numpy as np
from sklearn.mixture import GaussianMixture

import lambda3_detector.gate2.execution_path as ep

QUAL = {
    "python": "3.13.18",
    "machine": "x86_64",
    "system": "Linux",
    "cpu": "AMD EPYC 9V74 80-Core Processor",
    "libraries": dict(ep.VALIDATED),
    "array_api_dispatch": False,
    "pools": [
        {"internal_api": "openblas", "version": "0.3.34.237.2", "num_threads": 1,
         "architecture": "SkylakeX", "threading_layer": "pthreads"},
        {"internal_api": "openblas", "version": "0.3.31.dev", "num_threads": 1,
         "architecture": "SkylakeX", "threading_layer": "pthreads"},
    ],
}
OMP = {"internal_api": "openmp", "version": None, "num_threads": 1,
       "architecture": None, "threading_layer": "omp"}


class _SK:
    __version__ = ep.VALIDATED["scikit-learn"]

    @staticmethod
    def get_config():
        return {"array_api_dispatch": False}


def _detectors():
    rng = np.random.default_rng(7)
    X = rng.standard_normal((200, 4))
    g = GaussianMixture(2, covariance_type="full", random_state=0).fit(X)

    class D:
        gmm = g
        floor_gmm = g
        floor_pca = None

    return [D()]


DETS = _detectors()


def run(env):
    ep.runtime_environment = lambda: copy.deepcopy(env)
    _, info = ep.resolve(DETS)
    return info


def env_accepted(info):
    """True iff the environment predicate passed (rejection sets this reason)."""
    return info["reason"] != "unverified environment"


def omp(nt, **kw):
    p = dict(OMP)
    p["num_threads"] = nt
    p.update(kw)
    return p


def mut(**kw):
    e = copy.deepcopy(QUAL)
    e.update(kw)
    return e


def with_pools(*extra, base=None):
    e = copy.deepcopy(QUAL if base is None else base)
    e["pools"] = e["pools"] + [copy.deepcopy(p) for p in extra]
    return e


def blas_mut(idx, **kw):
    e = copy.deepcopy(QUAL)
    e["pools"][idx].update(kw)
    return e


CASES = []


def case(name, env, expect_env_ok):
    CASES.append((name, env, expect_env_ok))


# --- openmp pools must be ignored entirely (the E12 fix) -------------------
case("baseline qualifying (no openmp pool)", QUAL, True)
case("openmp nt=1", with_pools(omp(1)), True)
case("openmp nt=4", with_pools(omp(4)), True)
case("openmp nt=80", with_pools(omp(80)), True)
case("two openmp pools nt=4,nt=16", with_pools(omp(4), omp(16)), True)
case("openmp nt=4 with junk version/arch/layer",
     with_pools(omp(4, version="9.9.9", architecture="Nehalem",
                    threading_layer="whatever")), True)
case("openmp nt=0", with_pools(omp(0)), True)
case("openmp nt=None", with_pools(omp(None)), True)

# --- non-qualifying BLAS must fall back to Standard ------------------------
case("blas[0] nt=2", blas_mut(0, num_threads=2), False)
case("blas[1] nt=4", blas_mut(1, num_threads=4), False)
case("both blas nt=2", mut(pools=[dict(p, num_threads=2) for p in QUAL["pools"]]), False)
case("blas[0] version unknown", blas_mut(0, version="0.3.99"), False)
case("single blas pool only", mut(pools=[copy.deepcopy(QUAL["pools"][0])]), False)
case("no blas pool at all (openmp only)", mut(pools=[omp(4)]), False)
case("empty pool list", mut(pools=[]), False)
case("blas[0] architecture Haswell", blas_mut(0, architecture="Haswell"), False)
case("blas[1] threading_layer openmp", blas_mut(1, threading_layer="openmp"), False)
case("extra mkl pool nt=1",
     with_pools({"internal_api": "mkl", "version": "2024.1", "num_threads": 1,
                 "architecture": "SkylakeX", "threading_layer": "intel"}), False)
case("extra openblas pool, wrong arch",
     with_pools({"internal_api": "openblas", "version": "0.3.31.dev",
                 "num_threads": 1, "architecture": "Zen", "threading_layer": "pthreads"}),
     False)
case("extra openblas pool nt=2",
     with_pools({"internal_api": "openblas", "version": "0.3.31.dev",
                 "num_threads": 2, "architecture": "SkylakeX",
                 "threading_layer": "pthreads"}), False)

# --- the remaining E2 predicate terms, re-checked under this diff ----------
case("cpu EPYC 7763", mut(cpu="AMD EPYC 7763 64-Core Processor"), False)
case("cpu empty", mut(cpu=""), False)
case("python 3.11.9", mut(python="3.11.9"), False)
case("python 3.12.14", mut(python="3.12.14"), True)
case("machine aarch64", mut(machine="aarch64"), False)
case("system Darwin", mut(system="Darwin"), False)
case("array_api_dispatch True", mut(array_api_dispatch=True), False)
case("numpy 2.5.3", mut(libraries=dict(QUAL["libraries"], numpy="2.5.3")), False)
case("numba 0.68.0", mut(libraries=dict(QUAL["libraries"], numba="0.68.0")), False)


def main():
    ep.sklearn = _SK()
    os.environ["NSAD_GATE1_PATH"] = "Optimized"
    fails = []
    rows = []
    for name, env, expect in CASES:
        info = run(env)
        got = env_accepted(info)
        ok = got == expect
        rows.append({"case": name, "reason": info["reason"], "path": info["path"],
                     "env_predicate_passed": got, "expected": expect, "ok": ok})
        if not ok:
            fails.append(name)

    # ---- identity: openmp pools never appear, and never move the identity
    id_fails = []
    for nt in (1, 4, 80, None):
        for path in ("Standard", "Optimized"):
            base = ep.numerical_identity(path, copy.deepcopy(QUAL))
            withomp = ep.numerical_identity(path, with_pools(omp(nt)))
            if base != withomp:
                id_fails.append("identity moved: %s nt=%s" % (path, nt))
            if any(p["internal_api"] == "openmp" for p in withomp["pools"]):
                id_fails.append("openmp pool leaked into identity: %s nt=%s" % (path, nt))
    std = ep.numerical_identity("Standard", copy.deepcopy(QUAL))
    opt = ep.numerical_identity("Optimized", copy.deepcopy(QUAL))
    if any("num_threads" in p for p in std["pools"]):
        id_fails.append("Standard identity kept num_threads")
    if not all("num_threads" in p for p in opt["pools"]):
        id_fails.append("Optimized identity dropped num_threads")
    if ep.numerical_identity("Optimized", blas_mut(0, num_threads=2)) == opt:
        id_fails.append("Optimized identity ignored a BLAS num_threads change")
    if ep.numerical_identity("Standard", blas_mut(0, num_threads=2)) != std:
        id_fails.append("Standard identity reacted to a BLAS num_threads change")

    # ---- resolve() and numerical_identity() must filter by the same rule
    same_filter = (
        ep._numerical_pools.__code__.co_consts == ep._numerical_pools.__code__.co_consts
        and "_numerical_pools" in ep.resolve.__code__.co_names
        and "_numerical_pools" in ep.numerical_identity.__code__.co_names
    )
    if not same_filter:
        id_fails.append("resolve/numerical_identity do not share _numerical_pools")
    if "pools" in ep.resolve.__code__.co_consts:
        id_fails.append("resolve() still indexes env['pools'] directly")

    # ---- request gate
    ep.runtime_environment = lambda: copy.deepcopy(QUAL)
    os.environ["NSAD_GATE1_PATH"] = "Standard"
    r_std = ep.resolve(DETS)[1]
    if r_std["reason"] != "requested Standard" or r_std["path"] != "Standard":
        id_fails.append("Standard request not honoured: %r" % (r_std,))
    os.environ["NSAD_GATE1_PATH"] = "Turbo"
    try:
        ep.resolve(DETS)
        id_fails.append("invalid NSAD_GATE1_PATH accepted")
    except ValueError:
        pass
    os.environ.pop("NSAD_GATE1_PATH")
    r_def = ep.resolve(DETS)[1]
    if r_def["path"] != "Standard":
        id_fails.append("default is not Standard")

    out = {"cases": rows, "case_failures": fails, "invariant_failures": id_fails,
           "n_cases": len(rows), "n_case_ok": sum(1 for r in rows if r["ok"])}
    with open(sys.argv[1], "w") as fh:
        json.dump(out, fh, indent=1)
    for r in rows:
        print("%-5s %-44s reason=%-30s env_ok=%s" %
              ("OK" if r["ok"] else "FAIL", r["case"], r["reason"],
               r["env_predicate_passed"]))
    print("\ncases %d/%d ok; invariant failures: %s"
          % (out["n_case_ok"], out["n_cases"], id_fails or "none"))
    return 1 if fails or id_fails else 0


if __name__ == "__main__":
    sys.exit(main())
