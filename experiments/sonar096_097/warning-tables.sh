#!/usr/bin/env bash
# Preserve the exact pre-score source. Resolve one duplicate output column only.
set -euo pipefail
test "$#" -eq 1
echo '092e3f635434d5faba800ffa7e030831f36dac989c97e4e7a24c7888efb11df1  results97.py' | sha256sum --quiet -c -
test "$(grep -cF ' R=v["R"],' results97.py)" = 1
# Column R_s carries the physical endpoint residual in seconds. Policy R stays in ms.
sed '206s/ R=v/ R_s=v/' results97.py | "$PYTHON" - "$1"
