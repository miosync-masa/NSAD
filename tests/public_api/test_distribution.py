"""Release acceptance: build sdist -> wheel; install only wheel in a fresh venv.

Requires network access to the configured Python package index for dependencies.
No editable install, repository PYTHONPATH, QA classes, or optional extras.
"""

import os
from pathlib import Path
import subprocess
import sys
import venv
import zipfile

PROGRAM = r"""
import importlib.abc
import pathlib
import sys
import pickle
import numpy as np
class NoQA(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(part in ('tests', 'experiments', 'independent_verification') for part in fullname.split('.')):
            raise ImportError('QA import forbidden: ' + fullname)
sys.meta_path.insert(0, NoQA())
from lambda3_detector.model_builder import (
    fit_frozen_reference, fit_context_reference, save_reference, load_reference)
from lambda3_detector.preprocessing import CausalRateTransformer
from lambda3_detector.gate2 import NSADStreamingEngine
from context_conditioned_nsad.engine import ContextConditionedNSADEngine
import lambda3_detector, context_conditioned_nsad
for module in (lambda3_detector, context_conditioned_nsad):
    assert pathlib.Path(module.__file__).is_relative_to(pathlib.Path(sys.prefix))
root=pathlib.Path(sys.argv[2])
names=('counter','gauge','other')
x=np.random.default_rng(12).normal(size=(600,3))
live=x[:30].copy()
if sys.argv[1] == 'build':
    bundle=fit_frozen_reference(x,feature_names=names)
    ctx=fit_context_reference(x,['A']*300+['B']*300,feature_names=names)
    for key, model in [('core',bundle),('context',ctx)]:
        save_reference(model,root/(key+'.pkl'))
    engine=bundle.create_engine()
    assert engine.reference_sufficient
    engine.step_frame(live[0],frame_id=0,timestamp=0)
    engine.save_checkpoint(root/'engine.pkl')
    expected=engine.process_chunk(live[1:],frame_ids=np.arange(1,30),timestamps=np.arange(1,30))
    np.save(root/'expected.npy',expected.gate1_score)
    result=ContextConditionedNSADEngine(ctx).process_chunk(live,['A']*30)
    np.save(root/'context-expected.npy',result.gate1_score)
else:
    for key in ('core','context'):
        # The same guard also checks pickle global-class imports in a fresh process.
        with (root/(key+'.pkl')).open('rb') as f:
            class PublicOnly(pickle.Unpickler):
                def find_class(self,module,name):
                    assert not any(p in ('tests','experiments','independent_verification') for p in module.split('.'))
                    return super().find_class(module,name)
            PublicOnly(f).load()
    bundle=load_reference(root/'core.pkl',expected_feature_names=names)
    ctx=load_reference(root/'context.pkl',expected_feature_names=names)
    engine=NSADStreamingEngine.load_checkpoint(root/'engine.pkl',expected_feature_names=names)
    actual=engine.process_chunk(live[1:],frame_ids=np.arange(1,30),timestamps=np.arange(1,30))
    np.testing.assert_array_equal(actual.gate1_score,np.load(root/'expected.npy'))
    actual_ctx=ContextConditionedNSADEngine(ctx).process_chunk(live,['A']*30)
    np.testing.assert_array_equal(actual_ctx.gate1_score,np.load(root/'context-expected.npy'))
    try:
        load_reference(root/'core.pkl',expected_feature_names=names[::-1])
    except ValueError: pass
    else: raise AssertionError('feature-order mismatch was accepted')
    hold=ContextConditionedNSADEngine(ctx).process_chunk(live[:1],['UNSEEN'])
    assert hold.hold_mask[0] and not hold.normal_confirmed_mask[0]
    rates=CausalRateTransformer(feature_kinds=dict(counter='counter',gauge='instantaneous',other='instantaneous'),expected_sampling_interval=1)
    out=rates.process_chunk([[0,1,2],[10,1,2],[11,1,2]],feature_names=names,timestamps=[0,10,11])
    assert len(out.comm_loss_events)==1 and not out.observable_mask[1]
    for eng in (bundle.create_engine(),ContextConditionedNSADEngine(ctx)):
        args=() if isinstance(eng,NSADStreamingEngine) else (['A']*3,)
        r=eng.process_chunk(out.values,*args,frame_ids=out.frame_ids,timestamps=out.timestamps)
        assert not r.observable_mask[1]
print('isolated distribution acceptance:',sys.argv[1],'passed')
"""


def test_sdist_wheel_only_install_and_separate_process_restore(tmp_path):
    repo = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", NUMBA_NUM_THREADS="2")
    dist = tmp_path / "dist"
    # Default build constructs a wheel from the generated sdist, testing both artifacts.
    subprocess.run(
        [sys.executable, "-m", "build", "--outdir", str(dist)],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    wheel = next(dist.glob("*.whl"))
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        assert "context_conditioned_nsad/engine.py" in names
        assert "lambda3_detector/model_builder.py" in names
        assert not any(
            "/tests/" in n or "/experiments/" in n or n.startswith("tests/")
            for n in names
        )
    isolated = tmp_path / "installed"
    venv.EnvBuilder(with_pip=True).create(isolated)
    python = isolated / "bin/python"
    subprocess.run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            str(wheel),
        ],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [str(python), "-m", "pip", "check"], cwd=tmp_path, env=env, check=True
    )
    runner = tmp_path / "consumer.py"
    runner.write_text(PROGRAM)
    for mode in ("build", "restore"):
        subprocess.run(
            [str(python), "-I", str(runner), mode, str(tmp_path)],
            cwd=tmp_path,
            env=env,
            check=True,
        )
