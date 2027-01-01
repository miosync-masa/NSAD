"""No product dependencies, artificial dates only."""

from learn import initial
from stream import check_prefix, Online, POL
from scoring import truth


def check():
    model = initial()["B"]
    p = [
        dict(start=[0, 0, 0, 0], end=[20000000, 19990000, 10000, 9000])
        for _ in range(64)
    ]
    check_prefix(model, p)
    # Negative control for a mistaken smoke fixture: all records aliased one object.
    try:
        check_prefix(model, [p[0]] * 64)
    except AssertionError:
        pass
    else:
        raise AssertionError("past changed without being detected")
    model.update(warning_ms=120, critical_ms=150)
    job = dict(id="test", label="idle")
    service = [
        [j * 1000000000, j * 1000000000, j * 1000000000 + v * 1000000]
        for j, v in enumerate([120, 121, 151, 190, 80, 150, 100, 199, 101] + [99] * 55)
    ]
    ev, _, _ = truth(
        job, dict(id="test", service=service, loads={"events": [], "cycles": []}), model
    )
    assert (
        len(ev) == 1
        and ev[0]["j1"] == 1
        and ev[0]["j2"] == 2
        and ev[0]["confirm2"] == service[3][2]
    )
    model["threshold"]["last"] = 10
    policy = Online(model)
    assert [
        i
        for i, w in enumerate([11, 12, 9, 8, 13, 12, 8, 7, 6, 6, 7, 10, 11], 1)
        if policy.step(w, w + 1)["mask"] & (1 << POL.index("last"))
    ] == [1, 13]


if __name__ == "__main__":
    check()
