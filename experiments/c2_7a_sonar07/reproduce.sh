#!/usr/bin/env bash
# Local postprocessing only. Never call C2.5/C2.6 runners.
set -eu -o pipefail
umask 077
test "$#" = 2 || { echo "Usage: PYTHON=/absolute/python3.13 bash reproduce.sh analyse|full NEW_DIRECTORY"; exit 2; }
case "$1" in analyse|full) mode=$1;; *) exit 2;; esac
py=$(command -v "$PYTHON")
mkdir "$2"
out=$(cd "$2" && pwd)
cd "$(dirname "$0")"
export RESULT="$out/results"
export C2_BASE=$(cd ../.. && pwd)
export C25="$C2_BASE/experiments/c2_5_checkpoint_crossover"
export C26="$C2_BASE/experiments/c2_6_history_cost"
tmp=$(mktemp -d "$out/check.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
export C2_WORK="$tmp/fixture" C2_OUT="$tmp/out" NUMBA_CACHE_DIR="$tmp/cache"
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONOPTIMIZE PYTHONPATH C26_PATH C26_SUMMARY
sha256sum --quiet -c SHA256SUMS
"$py" -c 'import sys; assert sys.version_info[:2]==(3,13) and __debug__'
"$py" - <<'PYVERIFY'
import csv, hashlib, pathlib, zipfile
root = pathlib.Path.cwd().parents[1]
with open('versions.csv') as f:
    for r in csv.DictReader(f):
        path, _, inner = r['file_or_zip_member'].partition('!')
        if inner:
            with zipfile.ZipFile(root / path) as z:
                data = z.read(inner)
        else:
            data = (root / path).read_bytes()
        assert hashlib.sha256(data).hexdigest()==r['sha256'], (path, inner)
PYVERIFY
"$py" audit.py
"$py" sonar.py
"$py" report.py
if [ "$mode" = full ]; then
    mkdir "$C2_WORK" "$C2_OUT"
    unzip -q "$C25/kit/NSAD-C2-80fe8fa8.zip" -d "$tmp"
    (cd "$tmp/NSAD-C2" && sha256sum --quiet -c SHA256SUMS)
    export PYTHONPATH="$tmp/NSAD-C2:$C25/kit"
    "$py" "$tmp/NSAD-C2/fixture.py"
    sha256sum "$C2_WORK/fixture.v2" | cut -d' ' -f1 > "$out/fixture.sha256"
    "$py" schema.py "$out/schema.json"
    cmp schema.json "$out/schema.json"
    "$py" edges.py
    diff -qr results "$RESULT"
else
    diff -qr --exclude=boundary.csv results "$RESULT"
fi
echo "MATCH $mode"
