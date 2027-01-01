#!/usr/bin/env bash
# Public records only. Never invokes the runner or the product.
set -euo pipefail
umask 077
test "$#" -eq 1
mkdir "$1"
out=$(cd "$1" && pwd)
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONOPTIMIZE
sha256sum --quiet -c SHA256SUMS
sha256sum --quiet -c PARENT.sha256
"$PYTHON" check95.py
"$PYTHON" predict.py "$out/prior"
diff -qr prior "$out/prior"
"$PYTHON" aggregate.py "$out/results"
"$PYTHON" extra95.py "$out/results"
diff -qr results "$out/results"
"$PYTHON" render95.py "$out/results" "$out/report.html"
cmp report.html "$out/report.html"
echo 'MATCH SONAR-09.5'
