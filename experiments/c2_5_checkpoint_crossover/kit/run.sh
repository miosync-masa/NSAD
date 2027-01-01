#!/usr/bin/env bash
# Local only: bash run.sh smoke|mac|linux|extra /path/to/NSAD NEW_DIR
set -eu -o pipefail
umask 077
mode=$1
repo=$(cd "$2" && pwd)
kit=$(cd "$(dirname "$0")" && pwd)
py=$(command -v "${PYTHON:-python3}")
pin=80fe8fa8eff49dbe033218eec7ebbdc4f8d4a3b1
test "$(git -C "$repo" rev-parse "$pin^{commit}")" = "$pin"
case "$mode" in smoke|mac|linux|extra|check|initial|extended) ;; *) exit 2;; esac
mkdir "$3"
out=$(cd "$3" && pwd)
tmp=$(mktemp -d "$out/.trial.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
export C2_BASE=$tmp/base C2_WORK=$tmp/work C2_OUT=$out
mkdir "$C2_BASE" "$C2_WORK"
export PYTHONPATH="$tmp/NSAD-C2:$kit" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export TMPDIR=$tmp XDG_CACHE_HOME=$tmp/cache NUMBA_CACHE_DIR=$tmp/numba
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git -C "$repo" archive "$pin" context_conditioned_nsad lambda3_detector independent_verification/synthetic.py experiments/c1_sqlite/ledger.py | tar xf - -C "$C2_BASE"
cd "$kit"
"$py" -B - "$tmp" <<'PY'
from pathlib import Path
import hashlib,zipfile,sys
p=Path("NSAD-C2-80fe8fa8.zip")
if hashlib.sha256(p.read_bytes()).hexdigest()!="ee756b98a0a79861b67b54749e5d21136b3738b5c11ee7ffbfab884357dbf52e":raise ValueError("C2 archive")
root=Path(sys.argv[1])/"NSAD-C2"
with zipfile.ZipFile(p) as z:z.extractall(root.parent)
lines=(root/"SHA256SUMS").read_text().splitlines()
if len(lines)!=43:raise ValueError("C2 list")
for line in lines:
    sha,path=line.split('  ',1)
    if hashlib.sha256((root/path).read_bytes()).hexdigest()!=sha:raise ValueError(path)
PY
if [ "$(uname -s)" = Darwin ];then
  diskutil info "$(df -P "$out" | awk 'NR==2 {print $1}')" | grep -Ei 'File System Personality|Type \(Bundle\)' > "$out/filesystem.txt" || true
  grep -qi 'APFS' "$out/filesystem.txt" || { echo 'APFS not verified';exit 2; }
fi
"$py" -B "$tmp/NSAD-C2/fixture.py"
"$py" -B "$tmp/NSAD-C2/environment.py"
if [ "$mode" = smoke ];then
  "$py" -B pre.py smoke
  "$py" -B runner.py smoke:1:A0,A1,A2,B:smoke:1
else
  "$py" -B pre.py
  case "$mode" in
    check) exit 0;;
    initial)
      test "$(uname -s)" = Linux
      mkdir "$tmp/early"
      cp versions/measure0.py "$tmp/early/measure.py"
      for v in baseline grid; do cp "versions/$v.py" "$tmp/early/$v.py"; done
      "$py" -B "$tmp/early/baseline.py" baseline:3:A0,A1,A2,B:base:3
      "$py" -B "$tmp/early/grid.py" grid:3:A1,A2,B:grid:4 sweep:3:A1,A2,B:sweep:4
      "$py" -B runner.py refine.json:3:A1,A2,B:refine:3;;
    extended)
      "$py" -B fullcheck.py
      exit 0;;
    mac) "$py" -B runner.py baseline:3:A0,A1,A2,B:base:1 mix:3:A1,A2,B:mixed:1;;
    linux) "$py" -B runner.py baseline:3:A0,A1,A2,B:base:3 grid:3:A1,A2,B:grid:4 sweep:3:A1,A2,B:sweep:4;;
    extra) shift 3; "$py" -B runner.py "$@";;
  esac
fi
"$py" -B results.py "$out"
if [ -f report.py ]; then "$py" -B report.py "$out"; fi
"$py" -B collect.py "$out"

