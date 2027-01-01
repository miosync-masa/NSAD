"""Small deterministic coordinate & leakage checks, no engine calls."""

import numpy as np
from compare import centers, features, shift, waveform


def main():
    for scale in [1, 20, 1e-4]:
        assert np.allclose(
            centers(np.array([1.0, 2.0, 1.0]) * scale), [0.125, 0.5, 0.875]
        )
    y = np.r_[np.ones(8), np.ones(8) * 2]
    # Boundary indices 7, 8, 9 tie for the two flat plateaux. Earliest wins.
    assert shift(y) == (7, 1, 1)
    assert shift(y * 0 + 1)[2] == 0
    assert shift(-y + 4) == (7, -1, -1)
    a = dict(
        y=y,
        x={"N": np.ones(16), "D": np.ones(16), "CPU": y.copy()},
        origin="S08",
        arm="A2",
        case="middle",
        id="test",
        family="middle",
        rep=1,
        N=16,
        L=1,
        M=16,
        change=shift(y),
    )
    b = dict(a, id="ref", case="even")
    for r in waveform(a, [b]):
        assert r["location_error"] == 0 and r["norm_rmse"] == 0
    # A change to the j-th CPU reading must not change its own forecast or any earlier one.
    for j in range(1, 16):
        z = features(a, "CPU", "lag")
        a["x"]["CPU"][j] += 5
        assert np.array_equal(z[:j], features(a, "CPU", "lag")[:j])
    print("Clock, position and causal-index checks OK")


if __name__ == "__main__":
    main()
