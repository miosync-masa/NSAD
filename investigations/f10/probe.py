"""Diagnostic only; never modifies checked-in product code or thresholds.
Run from repository root: python -m investigations.f10.probe --output ...
"""

import argparse, json, os, pickle, platform, subprocess, time, types, sys, difflib, hashlib
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_info
from tests.gate2.experiments._v52_fixture import (
    fit_models,
    make_world,
    new_engine,
    RT_FIELDS_ALL,
)
from lambda3_detector.gate2.streaming_engine import StatefulGate1Engine


def delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    bad = ~((a == b) | (np.isnan(a) & np.isnan(b))) if a.dtype.kind == "f" else a != b
    loc = np.argwhere(bad)
    if not len(loc):
        return {"count": 0}
    out = {"count": len(loc), "first": loc[0].tolist()}
    if a.dtype.kind == "f":
        out["max_abs"] = float(np.max(np.abs(a[bad] - b[bad])))

        def ordered(x):
            i = int(np.float64(x).view(np.uint64))
            return (~i & ((1 << 64) - 1)) if i >> 63 else i | (1 << 63)

        out["max_ulp"] = max(
            abs(ordered(x) - ordered(y)) for x, y in zip(a[bad], b[bad])
        )
        idx = tuple(loc[0])
        out["first_values"] = [float(a[idx]), float(b[idx])]
    return out


def kernel_terms(g, X):
    n = (X - g._k_mean_feat) * g._k_inv_std_feat
    c = g._k_coef0
    terms = {
        "normalized": n,
        "kxx": (np.sum(n * n, axis=1) + c) ** 3,
        "t1": n @ g._k_mu1,
        "M2_product": n @ g._k_M2,
    }
    terms["t2"] = np.sum(terms["M2_product"] * n, axis=1)
    if len(n) == 1:
        terms["t3"] = np.array([np.dot(np.outer(n[0], n[0]).ravel(), g._k_M3 @ n[0])])
    else:
        n2 = (n[:, :, None] * n[:, None, :]).reshape(len(n), -1)
        terms["t3"] = np.sum((n2 @ g._k_M3) * n, axis=1)
    terms["cross"] = c**3 + 3 * c**2 * terms["t1"] + 3 * c * terms["t2"] + terms["t3"]
    terms["d2"] = np.maximum(terms["kxx"] - 2 * terms["cross"] + g._k_mean_term, 0)
    terms["distance"] = np.sqrt(terms["d2"])
    return terms


def row_method(method):
    def wrapped(self, X):
        rows = [method(self, np.ascontiguousarray(X[i : i + 1])) for i in range(len(X))]
        if isinstance(rows[0], tuple):
            return tuple(
                np.concatenate([r[j] for r in rows]) for j in range(len(rows[0]))
            )
        return np.concatenate(rows)

    return wrapped


def run(M, X, k, variant):
    e = new_engine(M)
    if variant in ("row_kernel", "row_both"):
        e.gate1._eval_kernel_batch = types.MethodType(
            row_method(StatefulGate1Engine._eval_kernel_batch), e.gate1
        )
    if variant == "deterministic":
        from .deterministic import evaluate

        e.gate1._eval_kernel_batch = types.MethodType(evaluate, e.gate1)
        e.gate1._eval_kernel_batch(np.zeros((1, e.n_features)))
    if variant in ("row_both", "deterministic"):
        e.gate1._eval_gmm_batch = types.MethodType(
            row_method(StatefulGate1Engine._eval_gmm_batch), e.gate1
        )
    outs = []
    events = {
        f: []
        for f in (
            "diagnosed_episodes",
            "lifecycle_decisions",
            "emitted_notifications",
            "retrospective_v51_episodes",
            "retrospective_v51_decisions",
        )
    }
    start = time.perf_counter()
    for s in range(0, len(X), k):
        o = e.process_chunk(X[s : s + k])
        outs.append(o)
        for f in events:
            events[f].extend(repr(x) for x in getattr(o, f))
    flush = e.flush()
    elapsed = time.perf_counter() - start
    # Per-chunk delivery can differ; compare content in chronological order.
    events["flush"] = repr(flush)
    return (
        {f: np.concatenate([getattr(o, f) for o in outs]) for f in RT_FIELDS_ALL},
        events,
        elapsed,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--cache", default="/tmp/nsad-f10-models.pkl")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--engine-commit")
    p.add_argument(
        "--variants",
        nargs="+",
        choices=["original", "row_kernel", "row_both", "deterministic"],
        default=["original", "row_kernel", "row_both", "deterministic"],
    )
    args = p.parse_args()
    if args.engine_commit:
        import tests.gate2.experiments._v52_fixture as fixture

        module = types.ModuleType("lambda3_detector.gate2._investigation_baseline")
        module.__file__ = str(
            Path("lambda3_detector/gate2/streaming_engine.py").resolve()
        )
        sys.modules[module.__name__] = module
        source = subprocess.check_output(
            [
                "git",
                "show",
                args.engine_commit + ":lambda3_detector/gate2/streaming_engine.py",
            ],
            text=True,
        )
        exec(compile(source, module.__file__, "exec"), module.__dict__)
        fixture.NSADStreamingEngine = module.NSADStreamingEngine
    tr, X, _ = make_world(521, d=12, n_train=2500, n_test=900)
    cache = Path(args.cache)
    if cache.exists():
        M = pickle.loads(cache.read_bytes())
    else:
        M = fit_models(tr)
        # factories are not used for inference and include local lambdas.
        M["g1"].det.scorer_factories = []
        cache.write_bytes(pickle.dumps(M))
    import numba, llvmlite, scipy, sklearn

    report = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "numba": numba.__version__,
            "llvmlite": llvmlite.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "blas": threadpool_info(),
            "cpu": subprocess.check_output(["lscpu"], text=True),
            "controls": {
                k: os.environ.get(k)
                for k in (
                    "NUMBA_DISABLE_JIT",
                    "NUMBA_CPU_NAME",
                    "OPENBLAS_CORETYPE",
                    "NPY_DISABLE_CPU_FEATURES",
                    "OPENBLAS_NUM_THREADS",
                )
            },
        },
        "engine_commit": args.engine_commit
        or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "runs": {},
        "intermediates": {},
    }
    for variant in args.variants:
        records = {}
        for k in ((333, 64, 16, 1) if args.reverse else (1, 16, 64, 333)):
            records[k] = run(M, X, k, variant)
        a, ea, _ = records[1]
        report["runs"][variant] = {
            str(k): {
                "digests": {f: hashlib.sha256(b[f].tobytes()).hexdigest() for f in b},
                "fields": {f: delta(a[f], b[f]) for f in a},
                "events_equal": ea == eb,
                "event_fields_changed": [key for key in ea if ea[key] != eb[key]],
                "event_diff": {
                    key: list(
                        difflib.unified_diff(
                            str(ea[key]).split(", "), str(eb[key]).split(", ")
                        )
                    )[:45]
                    for key in ea
                    if ea[key] != eb[key]
                },
                "seconds": t,
            }
            for k, (b, eb, t) in records.items()
        }
    g = new_engine(M).gate1
    Z = (X - g.clean_mu) * g.inv_clean_sd

    def terms(k):
        records = [kernel_terms(g, Z[s : s + k]) for s in range(0, len(Z), k)]
        return {key: np.concatenate([r[key] for r in records]) for key in records[0]}

    np.savez(
        Path(args.output).with_suffix(".npz"),
        Z=Z,
        mu=g._k_mean_feat,
        inv=g._k_inv_std_feat,
        M2=g._k_M2,
        M3=g._k_M3,
        mu1=g._k_mu1,
        c=g._k_coef0,
        mean=g._k_mean_term,
        prec=g._gmm_prec_chol[0],
        gmm_mu=g._gmm_means[0],
    )
    a = terms(1)
    for k in (16, 64, 333):
        b = terms(k)
        report["intermediates"][str(k)] = {key: delta(a[key], b[key]) for key in a}
    # Fixed shapes, different 8-byte offsets: distinguish shape from alignment.
    align = []
    for offset in range(8):
        buf = np.empty(Z.size + 8)
        view = buf[offset : offset + Z.size].reshape(Z.shape)
        view[:] = Z
        align.append(
            {
                "address_mod64": view.ctypes.data % 64,
                "difference": delta(
                    g._eval_kernel_batch(Z), g._eval_kernel_batch(view)
                ),
            }
        )
    report["alignment"] = align
    centered = Z - g._gmm_means[0]
    y_one = np.vstack(
        [centered[i : i + 1] @ g._gmm_prec_chol[0] for i in range(len(Z))]
    )
    y_batch = np.vstack(
        [centered[s : s + 16] @ g._gmm_prec_chol[0] for s in range(0, len(Z), 16)]
    )
    report["gmm_first_product"] = delta(y_one, y_batch)
    a209 = kernel_terms(g, Z[209:210])
    b209 = kernel_terms(g, Z[208:224])
    report["frame209_terms"] = {
        key: [np.asarray(a209[key][0]).tolist(), np.asarray(b209[key][1]).tolist()]
        for key in a209
    }
    report["versus_original_single"] = {}
    original, _, _ = run(M, X, 1, "original")
    for variant in ("row_both", "deterministic"):
        if variant not in args.variants:
            continue
        candidate, _, _ = run(M, X, 333, variant)
        report["versus_original_single"][variant] = {
            f: delta(original[f], candidate[f]) for f in original
        }
    from .deterministic import kernel

    report["B_assembly_has_fma"] = (
        any("vfmadd" in kernel.inspect_asm(sig) for sig in kernel.signatures)
        if getattr(kernel, "signatures", ())
        else None
    )
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
