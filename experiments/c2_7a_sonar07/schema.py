"""Compile widths of fixed types and memo references. No trial or byte measurements."""

import json
import pickle
import sys
import types
from pathlib import Path

from fixture import HOLD, Engine, bundle, eng

from wire import Wire, integer, string


class Slot:
    def __init__(self, key):
        self.key = key


class Nested:
    def __init__(self, obj):
        self.obj = obj


class Program:
    def __init__(self, protocol=5):
        self.seen = {}
        self.prog = []
        self.protocol = protocol
        self.shift = False
        self.index = None

    def emit(self, n):
        if type(n) == int and self.prog and type(self.prog[-1]) == int:
            self.prog[-1] += n
        else:
            self.prog.append(n)

    def memo(self, x):
        self.seen[id(x)] = (x, len(self.seen), self.shift)
        self.emit(1)

    def seq(self, values):
        n = len(values)
        if n == 0 or n > 3:
            self.emit(1)
        for v in values:
            self.walk(v)
        if n:
            self.emit(1)

    def walk(self, x):
        self.emit("|")
        if type(x) is Slot:
            if x.key == "tags":
                self.emit(["table", self.index])
                self.seen[id(x)] = (x, len(self.seen), False)
                self.shift = True
            else:
                self.emit(["counter", x.key])
                if x.key == "last":
                    self.index = len(self.seen)
                    self.seen[id(x)] = (x, self.index, False)
            return
        if x is None or type(x) == bool:
            self.emit(1)
            return
        if type(x) == int:
            self.emit(integer(x))
            return
        if type(x) == float:
            self.emit(9)
            return
        if id(x) in self.seen:
            _, i, shift = self.seen[id(x)]
            self.emit(["ref", i] if shift and i < 256 else 2 if i < 256 else 5)
            return
        if type(x) == str:
            self.emit(string(len(x.encode())))
        elif type(x) is Nested:
            if type(x.obj) is Slot:
                n = x.obj.key
            else:
                p = Program(4)
                p.walk(x.obj)
                n = Wire().execute(p.prog)
            self.emit(["bytes", n])
        elif type(x) == bytes:
            # The only plain bytes here are NumPy's raw array data in protocol 4.
            self.emit(["bytes", len(x)])
        elif isinstance(x, pickle.PickleBuffer):
            view = x.raw()
            self.emit(["bytes" if view.readonly else "array", view.nbytes])
        elif type(x) == tuple:
            self.seq(x)
            if not x:
                return
        elif type(x) in (dict, list):
            self.emit(1)
            self.memo(x)
            assert len(x) <= 1000
            if len(x) > 1:
                self.emit(1)
            if type(x) == dict:
                for k, v in x.items():
                    self.walk(k)
                    self.walk(v)
            else:
                for v in x:
                    self.walk(v)
            if x:
                self.emit(1)
            return
        elif isinstance(x, (type, types.FunctionType, types.BuiltinFunctionType)):
            self.walk(x.__module__)
            self.walk(x.__qualname__)
            self.emit(1)
        else:
            fn, args, *more = x.__reduce_ex__(self.protocol)
            state, items, kv = (more + [None] * 3)[:3]
            if fn.__name__ == "__newobj__":
                self.walk(args[0])
                self.walk(args[1:])
            else:
                self.walk(fn)
                self.walk(args)
            self.emit(1)
            self.memo(x)
            assert kv is None
            if items is not None:
                items = list(items)
                if len(items) > 1:
                    self.emit(1)
                for it in items:
                    self.walk(it)
                if items:
                    self.emit(1)
            if state is not None:
                self.walk(state)
                self.emit(1)
            return
        self.memo(x)


def structural_state(e):
    # Evaluate the frozen state selectors on an empty model. Intercept only the
    # four nested dumps on detached proxies, preserving object sharing and order.
    class Snapshot:
        def __init__(self, original):
            self.original = original

        def get_state(self):
            method = type(self.original).get_state
            context = dict(
                method.__globals__, pickle=types.SimpleNamespace(dumps=Nested)
            )
            return types.FunctionType(method.__code__, context)(self.original)

    view = types.SimpleNamespace(**vars(e))
    for k in [
        "_checkpoint_execution_info",
        "get_identity_fingerprint",
        "_clone_retro_queue_items",
    ]:
        setattr(view, k, getattr(e, k))
    for k in ["lifecycle_realtime", "lifecycle_retro_v51"]:
        if getattr(view, k) is not None:
            setattr(view, k, Snapshot(getattr(view, k)))
    state = Engine.get_state_dict(view)
    state.update(
        last_frame_id=Slot("frame"),
        auto_seq_counter=Slot("auto"),
        last_timestamp=0.0,
        last_context_tag=Slot("last"),
        n_context_switches=Slot("switch"),
    )
    state["op_counts"][HOLD] = Slot("hold")
    return state


def compile_schema():
    assert sys.version_info[:2] == (3, 13) and pickle.DEFAULT_PROTOCOL == 4
    e = Engine(bundle())
    s = structural_state(e)
    f = eng.CONTEXT_CHECKPOINT_FORMAT_VERSION
    h = "unseen_tag_counts"
    s[h] = Slot("tags")
    a = Program()
    a.walk(
        {
            "format_version": f,
            "include_fitted_models": False,
            "bundle": None,
            "state": s,
        }
    )
    b = Program()
    b.walk((Slot("q"), False, {k: v for k, v in s.items() if k != h}))
    v = Program()
    v.walk(
        {"format_version": f, "sha256": "0" * 64, "payload_bytes": Nested(Slot("raw"))}
    )
    return {"A2": a.prog, "B": b.prog, "envelope": v.prog}


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(
        json.dumps(compile_schema(), separators=(",", ":")) + "\n"
    )
