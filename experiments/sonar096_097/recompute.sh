#!/usr/bin/env bash
# Public records only. No measurement, workload or sealed input is used here.
set -euo pipefail
umask 077
test "$#" -eq 1
mkdir "$1"
out=$(cd "$1" && pwd)
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONOPTIMIZE
export PYTHONPATH=$PWD/../sonar095
sha256sum --quiet -c SHA256SUMS
sha256sum --quiet -c PARENT.sha256
"$PYTHON" tests97.py
"$PYTHON" phase.py "$out/phase"
bash warning-tables.sh "$out/warning"
"$PYTHON" summaries.py "$out"
"$PYTHON" descriptive.py "$out"
diff -qr reports "$out"
"$PYTHON" report.py "$out" "$out.html"
cmp report.html "$out.html"
echo 'MATCH SONAR-09.6 / 09.7'
