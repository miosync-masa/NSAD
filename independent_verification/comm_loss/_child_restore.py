"""Child process: restore a core-engine checkpoint and process the remaining frames."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from independent_verification.comm_loss._common import concat_jsonable, engine_counters  # noqa: E402
from lambda3_detector.gate2.streaming_engine import NSADStreamingEngine  # noqa: E402


def main() -> int:
    ck_path, npz_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    z = np.load(npz_path, allow_pickle=False)
    eng = NSADStreamingEngine.load_checkpoint(ck_path)
    r = eng.process_chunk(z["X"], frame_ids=list(z["fids"]), timestamps=list(z["ts"]))
    payload = {"tail": concat_jsonable([r]), "counters": engine_counters(eng),
               "pid": None, "identity": eng.get_identity_fingerprint()}
    pathlib.Path(out_path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
