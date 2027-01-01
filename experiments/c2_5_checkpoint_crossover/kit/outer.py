"""Experimental A2 only. No product imports replaced. Trusted local synthetic input."""

import hashlib, os, struct, tempfile, pickle, sys
from pathlib import Path
from time import perf_counter_ns as ns
from adapter import Session, identity, message, frame_bytes, require, digest_state
from fixture import Engine, HOLD, eng

F = eng.CONTEXT_CHECKPOINT_FORMAT_VERSION
HEADER = struct.Struct(">8s32sQQQQ?")  # binding covers stream + generation
REC = struct.Struct(">QQ32s32s")
SHA = hashlib.sha256


def stamp(info, k, t):
    if info is not None:
        info[k] = info.get(k, 0) + ns() - t


def encode(e, detail=None):
    # Mirror engine.py:2549-2566; exact external-model v2, no side file.
    t = ns()
    s = e.get_state_dict()
    stamp(detail, "state", t)
    t = ns()
    payload = {
        "format_version": F,
        "include_fitted_models": False,
        "bundle": None,
        "state": s,
    }
    raw = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    v2 = pickle.dumps(
        {"format_version": F, "sha256": SHA(raw).hexdigest(), "payload_bytes": raw},
        protocol=pickle.HIGHEST_PROTOCOL,
    )
    stamp(detail, "v2_pack", t)
    return v2


def syncfile(f):
    f.flush()
    if sys.platform == "darwin":
        import fcntl

        fcntl.fcntl(f.fileno(), fcntl.F_FULLFSYNC)
    else:
        os.fsync(f.fileno())


def extract(path, binding):
    blob = path.read_bytes()
    require(
        len(blob) > HEADER.size + 32 and SHA(blob[:-32]).digest() == blob[-32:],
        "outer hash",
    )
    magic, token, p, n, size, count, end = HEADER.unpack_from(blob)
    require(
        magic == b"NSADC25A"
        and token == binding
        and len(blob) == HEADER.size + REC.size * count + size + 32,
        "header",
    )
    logs = blob[HEADER.size : HEADER.size + count * REC.size]
    v2 = blob[HEADER.size + len(logs) : -32]
    last = 0
    seal = None
    for i, j, content, seal in REC.iter_unpack(logs):
        require(i == last < j, "gap")
        last = j
    require(
        last == p and count and seal == digest_state(binding, p, n, content, v2), "seal"
    )
    return p, n, logs, v2, end


class Outer:
    def __init__(
        self,
        path,
        b,
        restore=False,
        hook=None,
        stream="test",
        generation=1,
        detail=None,
    ):
        self.engine = Engine(b)
        self.p = self.q = 0
        self.path = path
        self.hook = hook
        self.binding = identity(self.engine, stream, generation)
        self.logs = bytearray()
        self.overhead = 0
        self.v2size = 0
        self.failed = self.busy = self.ended = False
        self.detail = detail
        if restore:
            p, n, logs, v2, end = extract(path, self.binding)
            with tempfile.TemporaryDirectory(dir=path.parent) as d:
                file = Path(d) / "legacy.v2"
                file.write_bytes(v2)
                self.engine = Engine.load_checkpoint(file, bundle=b)
            require(
                self.engine.op_counts[HOLD] == n
                and identity(self.engine, stream, generation) == self.binding,
                "identity",
            )
            self.p = self.q = p
            self.ended = end
            self.logs = bytearray(logs)
            self.v2size = len(v2)
        else:
            require(not path.exists(), "new destination")
        self.h = message(self.binding, self.p)

    def confirm(self, p, ops):
        require(not (self.busy or self.failed), "blocked")
        h = message(self.binding, p)
        stop = p
        for op in ops:
            h.update(frame_bytes(op.wire()))
            stop += 1
        for start, q, dg, _ in REC.iter_unpack(self.logs):
            if start == p:
                require(stop == q and h.digest() == dg, "mismatch")
                return q
        require(False, "no receipt")

    def apply(self, i, op):
        require(
            not (self.busy or self.failed or self.ended) and i == self.q,
            "invalid position",
        )
        try:
            self.h.update(frame_bytes(op.wire()))
            out = op.invoke(self.engine)
            self.q += 1
            self.ended = op.kind == "flush"
            return out
        except BaseException:
            self.failed = True
            raise

    def commit(self):
        require(not (self.busy or self.failed), "blocked")
        if self.p == self.q:
            return self.p
        self.busy = True
        d = self.detail
        tmp = None
        try:
            v = encode(self.engine, d)
            self.v2size = len(v)
            t = ns()
            n = self.engine.op_counts[HOLD]
            dg = self.h.digest()
            seal = digest_state(self.binding, self.q, n, dg, v)
            self.logs.extend(REC.pack(self.p, self.q, dg, seal))
            head = HEADER.pack(
                b"NSADC25A",
                self.binding,
                self.q,
                n,
                len(v),
                len(self.logs) // REC.size,
                self.ended,
            )
            h = SHA(head)
            h.update(self.logs)
            h.update(v)
            trailer = h.digest()
            self.overhead = ns() - t
            if d is not None:
                d["outer"] = d.get("outer", 0) + self.overhead
            t = ns()
            with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as f:
                tmp = f.name
                f.write(head)
                f.write(self.logs)
                f.write(v)
                f.write(trailer)
                stamp(d, "write", t)
                t = ns()
                syncfile(f)
                stamp(d, "sync_file", t)
            if self.hook:
                self.hook("before")
            t = ns()
            os.replace(tmp, self.path)
            tmp = None
            stamp(d, "replace", t)
            t = ns()
            fd = os.open(self.path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            stamp(d, "sync_dir", t)
            if self.hook:
                self.hook("before_ack")
            self.p = self.q
            self.h = message(self.binding, self.p)
            return self.p
        except BaseException:
            self.failed = True
            raise
        finally:
            if tmp:
                Path(tmp).unlink(missing_ok=True)
            self.busy = False


class Timed(Session):
    def _state(self):
        t = ns()
        s = super()._state()
        stamp(self.detail, "state", t)
        return s

    def _body(self):
        t = ns()
        s = super()._body()
        stamp(self.detail, "body_incl_state", t)
        return s

    def commit(self, reason="explicit"):
        t = ns()
        ret = super().commit(reason)
        if self.record and self.timed_p != ret:
            end = ns()
            self.points.append((self.p, end, end - t, self.bytes, 0, reason))
            self.timed_p = ret
        return ret

    def __init__(self, *a, **kw):
        self.detail = None
        self.record = False
        self.timed_p = 0
        self.points = []
        super().__init__(*a, **kw)
