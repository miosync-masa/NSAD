"""Isolated-process throughput/latency/memory comparison; no product mutation.
Each case fits the unchanged reference, warms 64 frames, then measures 256 single-frame calls/engine or 512 batch calls.
"""

import argparse, concurrent.futures, json, resource, subprocess, sys, time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_info
from context_conditioned_nsad import engine as current
from tests.numerical_contract.support import baselines


def case(d, kind, version, n_engines, workers, chunk):
    _, old = baselines()
    rng = np.random.default_rng(198)
    nref = 4000 if d == 38 else 1200
    q = nref // 4
    ref = rng.normal(size=(nref, d))
    ref[q : 2 * q] += 3
    ref[2 * q : 3 * q] += 6
    ref[3 * q :] += 9
    names = tuple(f"x{j}" for j in range(d))
    mod = old if version == "base" else current
    if kind == "core":
        initial, meta = mod.build_frozen_unconditioned_engine(
            ref, K=2, feature_names=names, expected_sampling_interval=1
        )
        factory = meta["factory"]
        regimes = initial.gate1.n_regimes
        del initial
    else:
        bundle = mod.fit_context_conditioned_bundle(
            ref,
            ["A"] * (nref // 2) + ["B"] * (nref // 2),
            arm_name=kind,
            K_per_context=1 if kind == "M2" else "auto",
            feature_names=names,
        )
        factory = lambda: mod.ContextConditionedNSADEngine(
            bundle, expected_sampling_interval=1
        )
        regimes = {tag: model.k_eff for tag, model in bundle.supported_contexts.items()}
    rss_pre = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    engines = [factory() for _ in range(n_engines)]
    measured = 512 * chunk if chunk > 1 else 256
    end = 64 + measured
    X = rng.normal(size=(end, d))
    X[160:200] += 4

    def call(i, start, n):
        e = engines[i]
        args = (
            ()
            if kind == "core"
            else (
                ["A" if (j // 37) % 2 == 0 else "B" for j in range(start, start + n)],
            )
        )
        t = time.perf_counter_ns()
        e.process_chunk(X[start : start + n], *args)
        return (time.perf_counter_ns() - t) / 1e6

    for i in range(n_engines):
        call(i, 0, 64)
    service = []
    ticks = []
    t = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(64, end, chunk):
            begin = time.perf_counter_ns()
            n = min(chunk, end - start)
            if workers == 1:
                service.extend(call(i, start, n) for i in range(n_engines))
            else:
                service.extend(pool.map(lambda i: call(i, start, n), range(n_engines)))
            ticks.append((time.perf_counter_ns() - begin) / 1e6)
    elapsed = time.perf_counter() - t
    dynamic = [
        (
            e.state_memory_bytes()
            if hasattr(e, "state_memory_bytes")
            else e.dynamic_state_memory_bytes()
        )
        for e in engines
    ]
    return dict(
        dimension=d,
        kind=kind,
        version=version,
        engines=n_engines,
        workers=workers,
        chunk=chunk,
        effective_regimes=regimes,
        reference_frames=nref,
        measured_frames=measured * n_engines,
        service_samples=len(service),
        elapsed_seconds=elapsed,
        frames_per_second=measured * n_engines / elapsed,
        service_p99_ms=float(np.percentile(service, 99)),
        tick_p99_ms=float(np.percentile(ticks, 99)),
        rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        rss_peak_before_engines_bytes=rss_pre,
        dynamic_state_bytes=dynamic,
        threadpools=threadpool_info(),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", nargs=6)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    if a.case:
        d, kind, version, n, w, c = a.case
        out = case(int(d), kind, version, int(n), int(w), int(c))
    else:
        out = []
        for d in (12, 38):
            for kind, n, w, c in [
                ("core", 1, 1, 1),
                ("core", 1, 1, 64),
                ("core", 16, 1, 1),
                ("core", 16, 4, 1),
                ("M2", 16, 4, 1),
                ("M3", 16, 4, 1),
            ]:
                for version in ("base", "candidate"):
                    dest = Path(a.output).with_suffix(
                        f".{d}-{kind}-{n}-{w}-{c}-{version}.json"
                    )
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "validation.canonical_row.benchmark",
                            "--case",
                            str(d),
                            kind,
                            version,
                            str(n),
                            str(w),
                            str(c),
                            "--output",
                            str(dest),
                        ],
                        check=True,
                    )
                    out.append(json.loads(dest.read_text()))
                    print(d, kind, n, w, c, version, flush=True)
    Path(a.output).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
