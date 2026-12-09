"""Verify actual records from the independent F10 scenario."""

import json
from tests.gate2.experiments._v52_fixture import make_world, fit_models, new_engine
from tests.numerical_contract.support import snapshot, schedule, random_schedule
from .prototype import install

train, x, _ = make_world(521, d=12, n_train=2500, n_test=900)
models = fit_models(train)
truth = snapshot(new_engine(models), x, [1] * len(x))
print(json.dumps({k: len(v) for k, v in truth["records"].items()}))
for combined in (False, True):
    install(combined)
    for cuts in [schedule(len(x), 64), random_schedule(len(x), 53)]:
        assert truth == snapshot(new_engine(models), x, cuts)
print("Both variants exactly matched source records, ledger and flush.")

# Exercise real notifications specifically on a fitted independent floor GMM.
from context_conditioned_nsad.engine import build_frozen_unconditioned_engine
from investigations.row_perf import prototype as prior

prior.StatefulGate1Engine._eval_kernel_batch = prior.kernel_ref
prior.StatefulGate1Engine._eval_gmm_batch = prior.reference
base, meta = build_frozen_unconditioned_engine(
    train, K=2, feature_names=[f"x{i}" for i in range(train.shape[1])]
)
assert not base.gate1._fast_gmm_ok
truth = snapshot(base, x, [1] * len(x))
print(json.dumps({k: len(v) for k, v in truth["records"].items()}))
assert (
    truth["records"]["emitted_notifications"] and truth["records"]["diagnosed_episodes"]
)
for combined in (False, True):
    install(combined)
    assert truth == snapshot(meta["factory"](), x, schedule(len(x), 64))
    assert truth == snapshot(meta["factory"](), x, random_schedule(len(x), 55))
print("Independent floor K=2 fallback also matches all records.")
