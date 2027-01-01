#!/usr/bin/env bash
# From a checkout containing the C2.5 ancestor. The output directory must be new.
set -eu -o pipefail
umask 077
case "$1" in analyse|smoke|run) mode=$1;; *) exit 2;; esac
repo=$(cd "$2" && pwd)
py=$(command -v "${PYTHON:-python3}")
pin=99344c979fc6a1c4c0323b82239162b943a922a4
test "$(git -C "$repo" rev-parse "$pin^{commit}")" = "$pin"
mkdir "$3"
dst=$(cd "$3" && pwd)
cd "$(dirname "$0")"
tmp=$(mktemp -d "$dst/work.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
export C2_BASE=$tmp/base C2_WORK=$tmp/fixture C2_OUT=$dst/data
export C25=$C2_BASE/experiments/c2_5_checkpoint_crossover
export C26_PATH=$dst/data C26_SUMMARY=$dst/results
export TMPDIR=$tmp NUMBA_CACHE_DIR=$tmp/cache PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir "$C2_BASE" "$C2_WORK" "$C2_OUT"
git -C "$repo" archive "$pin" context_conditioned_nsad lambda3_detector independent_verification/synthetic.py experiments/c1_sqlite/ledger.py experiments/c2_5_checkpoint_crossover | tar xf - -C "$C2_BASE"
export PYTHONPATH=$tmp/NSAD-C2:$C25/kit
(cd "$C25" && sha256sum --quiet -c SHA256SUMS)
if [ "$mode" = analyse ];then
    export C26_PATH=$PWD/data
    sha256sum --quiet -c SHA256SUMS
else
    echo "ee756b98a0a79861b67b54749e5d21136b3738b5c11ee7ffbfab884357dbf52e  $C25/kit/NSAD-C2-80fe8fa8.zip" | sha256sum -c -
    unzip -q "$C25/kit/NSAD-C2-80fe8fa8.zip" -d "$tmp"
    (cd "$tmp/NSAD-C2" && sha256sum --quiet -c SHA256SUMS)
    "$py" "$tmp/NSAD-C2/fixture.py"
    "$py" "$tmp/NSAD-C2/environment.py"
    "$py" - <<'PY'
import json,os
from pathlib import Path
a,b=[json.loads(p.read_text()) for p in (Path("data/environment.json"),Path(os.environ['C2_OUT'])/'environment.json')]
for key in ['source','sha256','model','supported','unsupported','reference_sufficient','pragmas']:
    if a[key]!=b[key]:raise ValueError(key)
if a['local_fixture_sha256']!=b['local_fixture_sha256']:
    print('Fixture byte SHA differs. Separate environment run, model identity matched.')
PY
    "$py" run.py "$mode"
    if [ "$mode" = smoke ]; then exit 0; fi
fi
"$py" collect.py
"$py" decompose.py
"$py" analyse.py
"$py" render.py
