"""Small synthetic boundary checks. No benchmark reruns or private inputs."""

import pickle
import tempfile
from pathlib import Path

from adapter import Limits, Session
from fixture import WORK, bundle, loss, step
from outer import REC, Outer

from audit import csvout
from schema import Program
from wire import Predictor, Wire, extra, integer


def main():
    model = bundle()
    pr = Predictor()
    edges = []

    def add(label, arm, i, expected, observed):
        edges.append(
            {
                "probe": label,
                "method": arm,
                "position": i,
                "prediction": expected,
                "actual": observed,
                "match": expected == observed,
            }
        )

    # Independent short serial-format probes using the public CPython protocol.
    for x in [
        9,
        10,
        99,
        100,
        255,
        256,
        65535,
        65536,
        2**31 - 1,
        2**31,
        2**32,
        2**63 - 1,
    ]:
        prog = Program()
        prog.walk(x)
        predicted = Wire().execute(prog.prog)
        add(
            "unsigned_integer",
            "protocol5",
            x,
            predicted,
            len(pickle.dumps(x, protocol=5)),
        )
    for n in (255, 256, 65535, 65536, 65537):
        obj = [b"X" * n, 37]
        prog = Program()
        prog.walk(obj)
        expected = Wire().execute(prog.prog)
        add(
            "binary_length",
            "protocol5",
            n,
            expected,
            len(pickle.dumps(obj, protocol=5)),
        )
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        root = Path(tmp)

        def test(label, tags, cuts, bop=9999, octets=262144):
            a = Outer(root / (label + ".a"), model)
            b = Session(
                root / (label + ".b"),
                model,
                create=True,
                limits=Limits(bop, 2048, octets),
            )
            n = 0
            switch = 0
            c = {}
            prev = None
            for i, tag in enumerate(tags, 1):
                switch += int(prev is not None and prev != tag)
                prev = tag
                c[tag] = c.get(tag, 0) + 1
                op = step(tag)
                a.apply(i - 1, op)
                b.apply(i - 1, op)
                if i not in cuts:
                    continue
                n += 1
                rec = tuple(
                    (1, len(s.encode()), integer(v), s is tag) for s, v in c.items()
                )
                sizes = {
                    x: pr.predict(x, i, switch, len(tag.encode()), rec)[
                        "predicted_payload_B"
                    ]
                    for x in ("A2", "B")
                }
                a.commit()
                if b.p != i:
                    b.commit("tail")
                assert (
                    a.p == b.p == i
                    and len(a.logs) == REC.size * n
                    and b.db.execute("SELECT COUNT(*) FROM receipt").fetchone()[0] == n
                )
                add(
                    label,
                    "A2",
                    i,
                    sizes["A2"] + sum(extra("A2", n, 0, 0).values()),
                    a.path.stat().st_size,
                )
                add(label, "B", i, sizes["B"], b.bytes)
            a.commit()
            b.commit()
            add(
                label + "_no_empty_commit",
                "B",
                len(tags),
                n,
                b.db.execute("SELECT COUNT(*) FROM receipt").fetchone()[0],
            )
            add(label + "_no_empty_commit", "A2", len(tags), n, len(a.logs) // REC.size)
            b.close()

        test(
            "utf8",
            ["a", "猫", "猫", "桁" + ("あ" * 84), "a" * 256, "z" * 255, "猫" * 86],
            set(range(1, 8)),
        )
        test(
            "repeat",
            [f"u{0:011d}" for i in range(257)],
            {1, 2, 9, 10, 99, 100, 255, 256, 257},
        )
        test(
            "new",
            [f"u{i:011d}" for i in range(1001)],
            {1, 2, 9, 10, 99, 100, 119, 120, 121, 254, 255, 256, 257, 999, 1000, 1001},
        )
        test("tail", [f"u{i % 2:011d}" for i in range(7)], {3, 6, 7}, 3)
        # Before-bytes commits are automatic on the next call, not an extra cut.
        db = Session(root / "cap", model, create=True, limits=Limits(99, 2048, 26))
        db.apply(0, step("a"))
        db.apply(1, step("猫"))
        add("before_bytes", "B", 2, 1, db.p)
        db.commit()
        add("before_bytes_tail", "B", 2, 2, db.p)
        db.close()
        db = Session(root / "empty", model, create=True, limits=Limits(99, 2048, 26))
        db.apply(0, loss(10.0))
        add("loss_no_delta", "B", 1, 0, db.used)
        db.commit()
        add("loss_advances_receipt", "B", 1, 1, db.p)
        add("loss_no_counts", "B", 1, 0, len(db.counts()))
        db.close()
    csvout("boundary", edges)
    print(len(edges), "probes", sum(e["match"] for e in edges), "matches")
    assert all(e["match"] for e in edges), [e for e in edges if not e["match"]][:5]


if __name__ == "__main__":
    main()
