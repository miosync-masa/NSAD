"""Release acceptance: build sdist -> wheel; install only wheel in a fresh venv.

Requires network access to the configured Python package index for dependencies.
No editable install, repository PYTHONPATH, QA classes, or optional extras.
"""

from email import message_from_bytes
import os
from pathlib import Path
import subprocess
import sys
import venv
import zipfile


def test_sdist_wheel_only_install_and_separate_process_restore(tmp_path):
    repo = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    route = env.setdefault("NSAD_GATE1_PATH", "Standard")
    env.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMBA_THREADING_LAYER="omp",
        NUMBA_NUM_THREADS="4",
    )
    dist = tmp_path / "dist"
    # Default build constructs a wheel from the generated sdist, testing both artifacts.
    subprocess.run(
        [sys.executable, "-m", "build", "--outdir", str(dist)],
        cwd=repo,
        env=env,
        check=True,
    )
    assert len(list(dist.glob("*.tar.gz"))) == 1
    wheel = next(dist.glob("*.whl"))
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        metadata = message_from_bytes(
            archive.read(next(n for n in names if n.endswith(".dist-info/METADATA")))
        )
        required = {
            line.split(">=")[0]
            for line in metadata.get_all("Requires-Dist")
            if ";" not in line
        }
        assert required == {
            "numpy",
            "numba",
            "scipy",
            "scikit-learn",
            "pandas",
            "PyWavelets",
            "joblib",
            "threadpoolctl",
        }
        assert "context_conditioned_nsad/engine.py" in names
        assert "lambda3_detector/model_builder.py" in names
        assert not any(
            "/tests/" in n or "/experiments/" in n or n.startswith("tests/")
            for n in names
        )
    isolated = tmp_path / "installed"
    venv.EnvBuilder(with_pip=True).create(isolated)
    python = isolated / "bin/python"
    constraints = (
        [
            "numpy==2.5.5",
            "scipy==1.18.1",
            "scikit-learn==1.9.1",
            "numba==0.68.1",
            "llvmlite==0.50.0",
        ]
        if route == "Optimized"
        else []
    )
    subprocess.run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            str(wheel),
            *constraints,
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
    runner.write_bytes(
        Path(__file__).with_name("distribution_consumer.py").read_bytes()
    )
    for mode in ("build", "restore"):
        subprocess.run(
            [str(python), "-I", str(runner), mode, str(tmp_path), route],
            cwd=tmp_path,
            env=env,
            check=True,
        )
