"""Only designated reference and calibration data reach fit()."""

import sys, math
from stream import *
from plan97 import *


def initial():
    f = Path("../sonar095/prior/frozen.json")
    assert sha(f) == "dc1fa44a76f55904842888d3b5af99f762b3268fc09b9672d7d3d745e6a21072"
    return {
        a: {
            **{
                p["model"]: p["coef"]
                for p in load(f)
                if p["arm"] == a and p["model"] in ["W", "WC"]
            },
            "reference": [0] * 63,
            "threshold": dict.fromkeys(POL, 1e12),
        }
        for a in ARMS97
    }


def original(id):
    return load(Path(id.split("-")[0]) / (id + ".json"))


def fit(source):
    result = initial()
    for a in ARMS97:
        m = result[a]
        ref = []
        for j in schedule97("train97"):
            if j["arm"] == a:
                ref.append(
                    list(
                        accumulate(
                            w - c for w, c in map(wc, original(j["id"])["points"][:-1])
                        )
                    )
                )
        assert len(ref) == 4
        m["reference"] = list(map(median, zip(*ref)))
        services = []
        scores = []
        for j in schedule97("cal97"):
            if j["arm"] != a:
                continue
            row = original(j["id"])
            scores.extend(replay(m, row["points"][:-1]))
            services.extend(
                (b - t) / 1e6
                for t, _, b in load(source / (j["id"] + ".json"))["service"]
            )
        assert len(services) == 1024 and len(scores) == 1008
        # At most one opportunity over the empirical threshold, before refractory filtering.
        m["threshold"] = {
            k: sorted(v[k] for v in scores if v[k] != None)[-2] for k in POL
        }
        m["base_ms"] = median(services)
        m["warning_ms"] = 1.2 * m["base_ms"]
        m["critical_ms"] = max(
            1.5 * m["base_ms"], sorted(services)[math.ceil(0.97 * len(services)) - 1]
        )
        m["cal_counts"] = {
            k: sum(v[k] != None and v[k] > m["threshold"][k] for v in scores)
            for k in POL
        }
    return result


if __name__ == "__main__":
    put("model.json", fit(Path(sys.argv[1])))
