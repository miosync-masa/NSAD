#!/usr/bin/env bash
# Use only published clock endpoints. Never collect new observations here.
set -euo pipefail
umask 077
test "$#" -eq 1
mkdir "$1"
out=$(cd "$1" && pwd)
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONOPTIMIZE PYTHONPATH
sha256sum --quiet -c SHA256SUMS
"$PYTHON" test_math.py
"$PYTHON" compare.py "$out/tables"
diff -qr tables "$out/tables"
"$PYTHON" evaluate09.py "$out/media"
diff -qr media "$out/media"
"$PYTHON" render.py "$out/report.html"
cmp report.html "$out/report.html"
echo 'MATCH SONAR-08 and SONAR-09'
