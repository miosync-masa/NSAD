"""Start never-launched allocations only. No replacement of the interrupted run."""

from bench96 import *

name = "test96"
root = Path(name)
jobs = load(name + ".json")
assert [p.stem for p in sorted(root.glob("*.json"))] == [v["id"] for v in jobs[:9]]
assert not (W / "hidden" / "test96-010.sealed").exists()
b = o.bundle()
assert len(os.listdir("/proc/self/task")) == 1
initial = load(root / "test96-001.json")
for row in jobs[10:]:
    limits(name)
    base.checkenv()
    o.wait([o.fork(one, root, b, row)])
    record = load(root / (row["id"] + ".json"))
    for key in ("source", "checks"):
        assert record[key] == initial[key]
    assert record["follow"]["buffer"] == initial["follow"]["buffer"]
print("test96 unstarted allocations complete", flush=True)
