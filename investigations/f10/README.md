# Reproduce the F10 numerical investigation

Read [REPORT.md](REPORT.md) for findings, limits and recommendation. All files in
this directory are investigation artifacts; none is imported by product code.
The code intentionally uses the independent QA fixture to investigate that exact
failure. It does not replace any production or QA implementation on disk.

From the repository root, use an environment with the project's dependencies,
pytest and (for formatting only) Black. Exact measured versions and CPU/BLAS
information are in `evidence/measurements.json`. Different builds may produce a
different rounding pattern or pass the original test.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p /tmp/f10-results
# Keep the original failure visible. On the recorded environment this exits 1.
python -m pytest tests/gate2/test_v521_f10_f11_independent.py::test_f10_realtime_channel_is_chunk_invariant -q
```

Run these subsequent commands separately even if that diagnostic test fails:

```sh
# Fits the original QA reference once; cache contains trusted local pickle.
python -m investigations.f10.probe --output /tmp/f10-results/candidate.json
# Same fitted reference and interpreter environment, old engine loaded from git.
python -m investigations.f10.probe \
  --engine-commit 24d47b395d2add8e4791f4c248a885f44d0684e7 \
  --output /tmp/f10-results/v521.json
python -m investigations.f10.probe --reverse --output /tmp/f10-results/reverse.json

NUMBA_DISABLE_JIT=1 python -m investigations.f10.probe \
  --variants original --output /tmp/f10-results/no-jit.json
NPY_DISABLE_CPU_FEATURES=AVX512F,AVX2,FMA3 python -m investigations.f10.probe \
  --variants original --output /tmp/f10-results/numpy-simd-off.json
# Optional, only on a CPU/BLAS build supporting this dispatch:
OPENBLAS_CORETYPE=Nehalem python -m investigations.f10.probe \
  --variants original --output /tmp/f10-results/nehalem.json

# Original assertion, unchanged, with in-memory experimental wrappers only.
python -m investigations.f10.prototype_test A
python -m investigations.f10.prototype_test B
python -m investigations.f10.benchmark --output /tmp/f10-results/benchmark.json

# Replay the recorded input without expensive search. Same numerical environment
# is needed to reproduce the exact threshold crossing.
python -m investigations.f10.boundary \
  --replay investigations/f10/evidence/boundary.json \
  --output /tmp/f10-results/boundary-replay.json
# Alternatively search up to 4,000 directions against unchanged thresholds:
python -m investigations.f10.boundary --output /tmp/f10-results/new-boundary.json
```

`--cache` selects the local fitted-reference pickle (default
`/tmp/nsad-f10-models.pkl`). Reuse that file for inference-only controls; use a new
cache path to test fitting differences. Do not load untrusted pickle files.
`probe.py` saves JSON and an adjacent NPZ with numerical kernel inputs. Its
successful exit means evidence was written, not that byte invariance passed:
inspect `runs`, `fields`, `digests`, `events_equal`, and `versus_original_single`.
`prototype_test.py` preserves pytest's actual exit code. No original assertion or
tolerance is changed. To repeat the original preceding-test-order control:

```sh
python -m pytest tests/gate2/test_v521_f10_f11_independent.py -q \
  -k 'random_chunking_matches_fixed_chunking or f10_realtime_channel_is_chunk_invariant'
```

## Minimal arithmetic-only reproduction

No model fitting, NSAD, Numba, LLVM or pytest is needed:

```sh
python investigations/f10/minimal.py
# Or use the exact numerical inputs emitted by probe.py:
python investigations/f10/minimal.py --inputs /tmp/f10-results/candidate.npz
```

For the measured Linux/NumPy ILP64 OpenBLAS build, trace the actual BLAS calls:

```sh
gcc -shared -fPIC investigations/f10/blas_trace.c -o /tmp/f10-blas-trace.so -ldl
# Set this to the NumPy OpenBLAS shared library recorded by threadpoolctl.
export TRACE_BLAS_LIBRARY=/absolute/path/to/numpy.libs/libscipy_openblas64_BUILD.so
LD_PRELOAD=/tmp/f10-blas-trace.so python investigations/f10/minimal.py
```

The interposer names and 64-bit dimension ABI are deliberately specific to this
NumPy build. Do not preload it with an LP64 BLAS or a different symbol ABI. It
fails explicitly if the target symbols cannot be resolved. It calls the original
functions and logs shapes; it does not implement replacement arithmetic.

## Evidence inventory

- `measurements.json`: environment, all output-field diffs/digests, intermediate
  values, revision comparison, interventions, timing/allocation measurements,
  the failed Haswell dispatch control and threshold-boundary results.
- `qa-ab-annotations.json`: independent A/B run's 24 PASS annotations, with the
  limitation that raw runner logs could not be downloaded.
- `boundary.json`: unchanged-threshold counterexample, with input hex floats.
- `blas-calls.txt`: observed GEMV/GEMM/DDOT call shapes for the minimal example.
- `original-test.txt`, `order-test.txt`: real failures, retained as evidence.
- `prototype-A-test.txt`, `prototype-B-test.txt`: unchanged original assertion
  passing under each experimental wrapper.

No workflow is added and no failing test is disabled. PR #50/#51/#53 remain on
hold; PR #54 remains DO NOT MERGE. Product adoption and independent final QA are
separate steps requiring approval.
