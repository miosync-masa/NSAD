# Integration probe (P1-A + P1-B + audit-basis repair)

A standalone harness for the four things the integration verdict turns on:

| Stage | What it measures |
|---|---|
| T1 | Public reference construction -- `fit_frozen_reference` / `fit_context_reference`, save/load round trip, refit determinism, and a separate-process load of a saved reference |
| T2 | Causal preprocessing state -- outage and counter-reset flagging, split invariance across four chunkings, prefix causality, and a separate-process state restore |
| T3 | Phase 2 engine state -- cross-process checkpoint restore at four cut points, state-dict round trip, refusal of a foreign reference, identity-fingerprint coverage |
| T4 | Wheel-only restore -- build the wheel, install it with its declared dependencies into a clean virtualenv, and restore in a separate process that cannot see this repository |

## Running

```bash
python independent_verification/integration/probe.py <scratch-dir> <out.json>
```

The scratch directory must not exist; it is created. The result JSON records
every check with its measured values. Acceptance requires 30 distinct passing
checks. Set `NSAD_GATE1_PATH` to `Standard` or, on a qualified host,
`Optimized`. The same route is checked in the parent and child interpreters.
The wheel-only child installs with the numerical versions used to save the
checkpoint. Product CI archives each result JSON and the public API JUnit XML.

## Design notes that matter if you change this

* `_child_runner.py` imports only `numpy` and `_common`, never the project, so
  it can run inside the T4 virtualenv where the repository is deliberately not
  importable.
* T4 passes `PYTHONPATH` as *only* the sandbox directory, and asserts that the
  virtualenv holds no `.pth` entry pointing back into this repository. That
  assertion is not decoration: this repository is normally installed in
  editable mode, so a single inherited path entry would make a wheel-only
  result read as true while being false.
* `_common.enc` encodes floats as hex for **comparison**. It is not a transport
  format -- `CausalRateTransformer.set_state` compares its config dict exactly
  and rightly refuses a re-encoded state, so engine state crosses the process
  boundary as pickle.
* `feature_kinds` must be `'counter'` or `'instantaneous'` for every feature;
  the preprocessing layer has no default and refuses anything else.
