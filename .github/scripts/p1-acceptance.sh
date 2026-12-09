#!/usr/bin/env bash
set -euo pipefail

route=${NSAD_GATE1_PATH:?set the expected execution route}
public_status=0
python -m pytest -q tests/public_api --junitxml "$RUNNER_TEMP/public-api-$route.xml" ||
    public_status=$?
python independent_verification/integration/probe.py \
    "$RUNNER_TEMP/p1-integration-$route" "$RUNNER_TEMP/p1-integration-$route.json"
test "$public_status" -eq 0
