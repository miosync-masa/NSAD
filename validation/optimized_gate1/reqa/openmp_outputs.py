"""PR #62 R8: compare cold restoration and real OpenMP sizes to uninterrupted inference."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from numba import threading_layer
from threadpoolctl import threadpool_info

from lambda3_detector.core.kernels_jit import compute_kernel_gram_matrix
from lambda3_detector.gate2.execution_path import numerical_identity
from lambda3_detector.gate2.streaming_engine import NSADStreamingEngine
from tests.gate2.experiments._v52_fixture import fit_models, make_world, new_engine
from tests.numerical_contract.support import canonical


def require_cold():
    try:
        threading_layer()
    except ValueError:  # Numba reports that the threading layer is not initialized.
        return
    raise AssertionError("Numba threading layer already initialized")


def digest(value):
    return hashlib.sha256(
        json.dumps(canonical(value), sort_keys=True).encode()
    ).hexdigest()


def observe(engine, stream):
    assert engine.execution_info["path"] == os.environ["NSAD_GATE1_PATH"]
    hashes = []
    notifications = 0
    for start in range(0, len(stream), 97):
        result = engine.process_chunk(stream[start : start + 97])
        hashes.append(digest(result))
        notifications += len(result.emitted_notifications)
    hashes.append(digest(engine.flush()))
    return hashes, notifications


def openmp_sizes():
    return [
        p["num_threads"] for p in threadpool_info() if p["internal_api"] == "openmp"
    ]


def child(directory, cold):
    require_cold()
    if not cold:
        before = openmp_sizes()
        compute_kernel_gram_matrix(np.eye(4))
        assert threading_layer() == "omp"
        assert sorted(openmp_sizes()) == sorted(
            before + [int(os.environ["NUMBA_NUM_THREADS"])]
        )
    checkpoint = "prefix" if cold else "initial"
    engine = NSADStreamingEngine.load_checkpoint(directory / checkpoint)
    if cold:
        require_cold()
    stream = np.load(directory / "stream.npy")
    hashes, count = observe(engine, stream[97:] if cold else stream)
    info = engine.execution_info
    print(
        json.dumps(
            [
                hashes,
                count,
                digest(numerical_identity(info["path"], info["environment"])),
            ]
        )
    )


def run():
    require_cold()
    train, stream, _ = make_world(521, d=12, n_train=2500, n_test=900)
    models = fit_models(train)
    reference = new_engine(models)
    info = reference.execution_info
    identity = digest(numerical_identity(info["path"], info["environment"]))
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        np.save(directory / "stream.npy", stream)
        writer = new_engine(models)
        writer.save_checkpoint(directory / "initial")
        prefix = writer.process_chunk(stream[:97])
        writer.save_checkpoint(directory / "prefix")
        require_cold()
        hashes, count = observe(reference, stream)
        assert hashes[0] == digest(prefix) and count > 0
        for kind, threads in (("cold", 4), ("warm", 1), ("warm", 4), ("warm", 8)):
            env = dict(
                os.environ, NUMBA_THREADING_LAYER="omp", NUMBA_NUM_THREADS=str(threads)
            )
            output = subprocess.check_output(
                [sys.executable, "-m", __spec__.name, tmp, kind], env=env, text=True
            )
            observed, emitted, child_identity = json.loads(output)
            cold = kind == "cold"
            assert observed == (hashes[1:] if cold else hashes)
            assert emitted == count - (len(prefix.emitted_notifications) if cold else 0)
            assert child_identity == identity
            print(info["path"], kind, threads, digest(observed), emitted, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        child(Path(sys.argv[1]), sys.argv[2] == "cold")
