"""Byte arithmetic for the pinned all-HOLD schema. Does not import product or pickle."""

import json
from functools import lru_cache
from pathlib import Path


def integer(x):
    if 0 <= x <= 255:
        return 2
    if 256 <= x <= 65535:
        return 3
    if -(1 << 31) <= x < 1 << 31:
        return 5
    n = ((x if x >= 0 else ~x).bit_length() + 8) // 8
    return n + (2 if n < 256 else 5)


def string(n):
    return n + (2 if n <= 255 else 5 if n < 2**32 else 9)


class Wire:
    """A PROTO prefix, frames opened by data and closed at object boundaries."""

    def __init__(self):
        self.total = 2
        self.pending = self.frames = self.framing = 0
        self.counters = self.memo_shift = self.table_marks = self.key_octets = (
            self.key_code
        ) = self.values = 0

    def seal(self):
        if self.pending:
            framed = self.pending >= 4
            self.frames += framed
            self.framing += 9 * framed
            self.total += self.pending + 9 * framed
            self.pending = 0

    def boundary(self):
        if self.pending >= 65536:
            self.seal()

    def binary(self, n, kind):
        header = 9 if kind == "array" else string(n) - n
        if n >= 65536:
            self.seal()
            self.total += header + n
        else:
            self.pending += header + n

    def table(self, rows, idx):
        K = sum(size for size, _, _, _ in rows)
        self.pending += 2  # EMPTY_DICT, MEMOIZE
        self.table_marks += 2
        pos = 0
        for count, klen, vl, shared in rows:
            kl = 2 if shared and idx < 256 else 5 if shared else string(klen) + 1
            self.key_octets += count * (0 if shared else klen)
            self.key_code += count * (kl - (0 if shared else klen))
            self.values += count * vl
            # At every key/value boundary CPython tests the frame. Skip identical
            # entries entirely inside the current frame and SETITEMS batch.
            while count:
                if K > 1 and pos % 1000 == 0:
                    self.pending += 1
                    self.table_marks += 1
                span = min(1000 - pos % 1000, count)
                while span:
                    self.boundary()
                    take = min(span, (65536 - self.pending) // (kl + vl))
                    if take:
                        self.pending += take * (kl + vl)
                    else:
                        take = 1
                        self.pending += kl
                        self.boundary()
                        self.pending += vl
                    pos += take
                    count -= take
                    span -= take
                if pos % 1000 == 0 or pos == K:
                    self.pending += 1
                    self.table_marks += 1
        if K and K % 1000 == 0:
            self.pending += 2  # trailing empty MARK, SETITEMS (CPython C dict path)
            self.table_marks += 2

    def execute(self, prog, args=None, rows=()):
        args = args or {}
        shift = sum(z[0] for z in rows if not z[-1])
        for op in prog:
            if isinstance(op, int):
                self.pending += op
            elif op == "|":
                self.boundary()
            else:
                name, arg = op
                if name == "table":
                    self.table(rows, arg)
                elif name == "counter":
                    n = args[arg]
                    self.pending += n
                    self.counters += n
                elif name == "ref":
                    n = 2 if arg + shift < 256 else 5
                    self.pending += n
                    self.memo_shift += n - (2 if arg < 256 else 5)
                elif name in ("bytes", "array"):
                    self.binary(args.get(arg, arg), name)
                else:
                    raise ValueError(name)
        self.pending += 1  # STOP
        self.seal()
        return self.total


class Predictor:
    def __init__(self, path="schema.json"):
        self.spec = json.loads(Path(path).read_text())
        self._calc = lru_cache(maxsize=None)(self._calc)

    def predict(self, arm, pos, switches, last_bytes, rows):
        args = tuple(integer(v) for v in (pos, pos - 1, switches)) + (
            string(last_bytes) + 1,
        )
        return self._calc(arm, args, tuple(rows) if arm == "A2" else ())

    def _calc(self, arm, key, rows):
        p, f, s, last = key
        args = {"q": p, "auto": p, "hold": p, "frame": f, "switch": s, "last": last}
        w = Wire()
        inner = w.execute(self.spec[arm], args, rows)
        if arm == "A2":
            outer = Wire()
            payload = outer.execute(self.spec["envelope"], {"raw": inner})
            envelope = payload - inner
        else:
            payload = inner
            envelope = 0
        terms = {
            "envelope_B": envelope,
            "frame_B": w.framing,
            "position_status_last_B": w.counters,
            "late_reference_B": w.memo_shift,
            "table_delim_B": w.table_marks,
            "tag_text_B": w.key_octets,
            "tag_opcode_B": w.key_code,
            "count_value_B": w.values,
        }
        terms["fixed_schema_B"] = payload - sum(terms.values())
        return dict(predicted_payload_B=payload, **terms)


def extra(arm, j, registered, changed_bytes):
    if arm == "A2":
        return {"fixed_B": 105, "receipt_B": 80 * (registered + j), "delta_B": 0}
    return {"fixed_B": 48, "receipt_B": 80, "delta_B": changed_bytes}
