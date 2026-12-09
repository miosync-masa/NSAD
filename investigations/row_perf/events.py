"""Verify actual records from the independent F10 scenario."""

import json
from tests.gate2.experiments._v52_fixture import make_world, fit_models, new_engine
from tests.numerical_contract.support import snapshot, schedule, random_schedule
from . import prototype as p

train, x, _ = make_world(521, d=12, n_train=2500, n_test=900)
models = fit_models(train)
truth = snapshot(new_engine(models), x, [1] * len(x))
print(json.dumps({k: len(v) for k, v in truth["records"].items()}))
for g, k in [(p.evaluate, p.kernel), (p.compiled, p.native_kernel)]:
    p.StatefulGate1Engine._eval_gmm_batch = g
    p.StatefulGate1Engine._eval_kernel_batch = k
    for cuts in [schedule(len(x), 64), random_schedule(len(x), 53)]:
        assert truth == snapshot(new_engine(models), x, cuts)
print("Both variants exactly matched source records, ledger and flush.")
