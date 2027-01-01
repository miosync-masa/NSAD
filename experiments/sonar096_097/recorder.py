"""Separate S10 collector. The public side never loads its files."""

import gc, os, hashlib, time, resource, json
from pathlib import Path

now = time.perf_counter_ns
fsync = os.fsync
folder = Path(os.environ["W"]) / "hidden"
schema = {
    "gc": ["mono_ns", "phase", "generation"],
    "capacity": ["mono_ns", "position", "shallow_B"],
    "call": ["operation", "before", "after"],
    "stamp": [
        "mono_ns",
        "thread_ns",
        "runqueue_ns",
        "voluntary_switches",
        "preemptions",
    ],
}


def stamp():
    r = resource.getrusage(resource.RUSAGE_THREAD)
    with open("/proc/thread-self/schedstat") as f:
        queue = int(f.read().split()[1])
    return [now(), time.thread_time_ns(), queue, r.ru_nvcsw, r.ru_nivcsw]


class Connection:
    def __init__(self, db, f):
        self.db = db
        self.f = f

    def __getattr__(self, k):
        return getattr(self.db, k)

    def execute(self, sql, *args):
        if sql in ("BEGIN IMMEDIATE", "COMMIT"):
            return self.f(sql, self.db.execute, sql, *args)
        return self.db.execute(sql, *args)


class Capture:
    def __init__(self, key, a, b, enable):
        self.id = key
        self.live = enable
        self.a = a
        self.sqlite = b
        if not enable:
            return
        self.log = {"gc": [], "call": [], "capacity": []}
        self.i = 0
        if b:
            a.db = Connection(a.db, self.call)
        else:
            os.fsync = self.sync
        gc.callbacks.append(self.on_gc)
        self.t = now()

    def on_gc(self, k, info):
        self.log["gc"].append([now(), k, info["generation"]])

    def sync(self, fd):
        self.i += 1
        return self.call("file" if self.i % 2 else "parent", fsync, fd)

    def call(self, k, fn, *args):
        before = stamp()
        v = fn(*args)
        self.log["call"].append([k, before, stamp()])
        return v

    def size(self, p):
        if self.live:
            obj = self.a.delta if self.sqlite else self.a.engine.unseen_tag_counts
            self.log["capacity"].append([now(), p, obj.__sizeof__()])

    def finish(self, n, lo, hi):
        if not self.live:
            return None
        end = now()
        gc.callbacks.remove(self.on_gc)
        if self.sqlite:
            self.a.db = self.a.db.db
        else:
            os.fsync = fsync
        assert self.t <= lo < hi <= end
        assert len(self.log["call"]) == 2 * n
        for k, entries in self.log.items():
            times = (
                [v[0] for v in entries]
                if k != "call"
                else [v[0] for item in entries for v in item[1:]]
            )
            assert times == sorted(times) and all(self.t <= x <= end for x in times)
        body = json.dumps(
            dict(id=self.id, begin=self.t, end=end, schema=schema, **self.log),
            separators=(",", ":"),
        ).encode()
        f = folder / (self.id + ".sealed")
        with f.open("xb") as sink:
            sink.write(body)
            sink.flush()
            fsync(sink.fileno())
        f.chmod(0o400)
        return dict(
            id=self.id,
            sha256=hashlib.sha256(body).hexdigest(),
            clock="perf_counter_ns",
            ordered_inside_capture=True,
            sync_events=2 * n,
            columns=schema,
            scope="A2 file + parent or C2 BEGIN IMMEDIATE + COMMIT / capacity sampled at cuts / GC",
        )
