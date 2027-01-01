"""Streaming policies. No run identity, stimulus, truth, service clock or future rows."""

from statistics import median

POL = ["div", "share", "drift", "last", "ewma", "error", "R", "progress"]
BASELINES = POL[3:]


def forecast(b, n):
    return b[0] + sum(x * y for x, y in zip(b[1:], n, strict=True))


class Online:
    def __init__(self, model):
        self.m = model
        self.w = self.c = self.ew = 0.0
        self.j = 0
        self.previous = None
        self.recent = []
        self.active = set()
        self.until = dict.fromkeys(POL, 0)
        self.quiet = dict.fromkeys(POL, 0)

    def step(self, w, c):
        # w,c in ms for the stop that just completed
        self.j += 1
        self.w += w
        self.c += c
        self.ew = w if self.j == 1 else 0.7 * self.ew + 0.3 * w
        self.recent = (self.recent + [(w, c)])[-4:]
        level = sum(a for a, b in self.recent)
        pred = forecast(self.m["W"], (self.w, w))
        pred2 = forecast(self.m["WC"], (self.w, w, self.c, c))
        x = dict(
            div=abs(pred2 - pred),
            share=sum(a - b for a, b in self.recent) / level
            if self.j >= 4 and level >= 0.1
            else None,
            drift=abs(self.w - self.c - self.m["reference"][self.j - 1]),
            last=w,
            ewma=self.ew,
            error=abs(w - self.previous) if self.previous != None else None,
            R=w - c,
            progress=self.j,
        )
        self.previous = pred
        mask = 0
        for i, k in enumerate(POL):
            if x[k] == None:
                continue
            hit = x[k] > self.m["threshold"][k]
            self.quiet[k] = 0 if hit else self.quiet[k] + 1
            if self.quiet[k] >= 2:
                self.active.discard(k)
            if hit and k not in self.active:
                self.active.add(k)
                if self.j >= self.until[k]:
                    mask |= 1 << i
                    self.until[k] = self.j + 12
        return dict(pred_W=pred, pred_WC=pred2, mask=mask, **x)


def wc(v):
    a, b = v["start"], v["end"]
    return (b[0] - a[0]) / 1e6, ((b[2] - a[2]) + (b[3] - a[3])) / 1e3


def replay(model, points):
    s = Online(model)
    return [s.step(*wc(t)) for t in points]


def check_prefix(model, points):
    import copy

    p = points[:-1]
    for i in [1, 15, 31, 48, 62]:
        q = copy.deepcopy(p)
        for t in q[i:]:
            t["end"][0] += 500000000
            t["end"][2] += 150000
        left, right = replay(model, p), replay(model, q)
        assert left[:i] == right[:i] and left[i:] != right[i:]
