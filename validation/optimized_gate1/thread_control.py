"""Compare continuation after a real cross-process BLAS pool-size change."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits
from context_conditioned_nsad.engine import build_frozen_unconditioned_engine
from lambda3_detector.gate2.streaming_engine import (
    CheckpointIdentityError,
    NSADStreamingEngine,
)
from tests.numerical_contract.support import FIELDS, RECORDS, canonical


def continuation(engine, x):
    out = engine.process_chunk(x)
    data = {k: canonical(getattr(out, k)) for k in (*FIELDS, *RECORDS)}
    data["flush"] = canonical(engine.flush())
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def sizes():
    return {p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"}


def child(directory, threads):
    assert sizes() == {threads}, sizes()
    e = NSADStreamingEngine.load_checkpoint(directory / "state")
    assert e.execution_info["path"] == os.environ["NSAD_GATE1_PATH"]
    print(continuation(e, np.load(directory / "tail.npy")))


def parent():
    for d in (12, 38):
        rng = np.random.default_rng(681)
        train = rng.normal(size=(4000, d))
        train[2000:] += 3
        x = rng.normal(size=(420, d))
        x[120:280] += 4
        for mode in ("Standard", "Optimized"):
            os.environ["NSAD_GATE1_PATH"] = mode
            e, _ = build_frozen_unconditioned_engine(
                train, K=2, feature_names=[f"x{i}" for i in range(d)]
            )
            assert e.execution_info["path"] == mode
            e.process_chunk(x[:64])
            with tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                np.save(directory / "tail.npy", x[64:])
                with threadpool_limits(limits=4, user_api="blas"):
                    assert sizes() == {4}
                    if mode == "Standard":
                        e.save_checkpoint(directory / "state")
                    else:
                        try:
                            e.save_checkpoint(directory / "state")
                        except CheckpointIdentityError:
                            pass
                        else:
                            raise AssertionError("Optimized accepted pool drift")
                if mode == "Optimized":
                    e.save_checkpoint(directory / "state")
                expected = continuation(e, x[64:])
                for threads in ((1, 4) if mode == "Standard" else (1,)):
                    proc = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            __spec__.name,
                            str(directory),
                            str(threads),
                        ],
                        capture_output=True,
                        text=True,
                        env=dict(os.environ, OPENBLAS_NUM_THREADS=str(threads)),
                        check=True,
                    )
                    assert proc.stdout.strip().splitlines()[-1] == expected, (
                        mode,
                        d,
                        threads,
                        proc.stdout,
                        expected,
                    )
                    print(d, mode, threads, expected, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        child(Path(sys.argv[1]), int(sys.argv[2]))
    else:
        parent()
