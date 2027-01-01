"""Input-only schedules. No recorded outcomes or serialized payloads."""

from itertools import accumulate
from math import ceil

from wire import extra, integer


def run(n, count, alias=0):
    if n:
        yield n, 12, integer(count), bool(alias)


def cycle(pre, k, n):
    cycles, r = divmod(n, k)
    total = max(pre, min(k, n))
    alias = n <= k and n > pre
    assert pre == 0 or pre >= k
    yield from run(r - int(alias and r > 0), cycles + 1 + int(pre > 0))
    if cycles:
        yield from run(k - r - int(alias and not r), cycles + int(pre > 0))
    if alias:
        yield from run(1, 1, True)
    if pre:
        yield from run(pre - k, 1)
    assert total > 0


def past(t):
    k, bop, pre, n = [int(t[k]) for k in ["k", "bop", "pre", "n"]]
    bounded = t["cap"] == "bounded"
    keys = 2048 if bounded else n + 1
    # Fixed 24 B cost; even 2048 fresh tags cannot hit 262144 B.
    assert 24 * keys <= max(262144, 0 if bounded else 24 * (n + 1))
    reg = ceil(pre / min(bop, keys))
    if t["kind"] == "mix":
        assert n == 4096 and bop == 2048 and not pre
        labels = []
        for i in range(n):
            if i and i % 1024 == 0:
                labels.append(None)
            labels.append(i if i % 4 == 0 else "thin" if i % 4 == 1 else None)
        tags = set()
        for j, i in enumerate(range(0, len(labels), bop), 1):
            sub = labels[i : i + bop]
            z = set(sub) - {None}
            tags |= z
            yield (
                j,
                i + len(sub),
                len(tags),
                len(z),
                sum(16 if a == "thin" else 24 for a in z),
                0,
                None,
                None,
            )
        return
    L = min(bop, keys) if k >= keys else bop
    for j, i in enumerate(range(0, n, L), 1):
        p = min(n, i + L)
        d = min(p - i, k)
        K = max(pre, min(p, k))
        switches = max(0, pre - 1) + int(pre > 1) + (p - 1 if k != 1 else 0)
        yield j, p + pre, K, d, 24 * d, reg, switches, tuple(cycle(pre, k, p))


def current(c):
    p = c["pre"]
    L = c["L"]
    for j, total in enumerate(accumulate(c["add"]), 1):
        p += L
        if c["study"] == "II":
            d = int(c["family"])
            k = 2048
            changes = 2047 + (j if d == 1 else j * L)
            if d == 1:
                rows = (*run(j, 1 + L), *run(k - j, 1))
            else:
                assert (ceil(j * d / k) * (L // d) + 1) < 256
                rows = tuple(run(k, 1))  # widths are identical throughout
        else:
            d = c["add"][j - 1] + 1
            changes = 2 * total
            k = total + 1
            rows = (*run(1, p - total), *run(total, 1))
        assert (
            d <= 2048 and 24 * d < 262144 and (k, d) == (c["Kj"][j - 1], c["Dj"][j - 1])
        )
        yield j, p, k, d, 24 * d, 1, changes, rows


def forecast(predictor, arm, sequence):
    last = 0
    for j, p, k, d, changed, r, switch, rows in sequence:
        rec = dict(
            j=j,
            p=p,
            K=k,
            D=d,
            switches=switch,
            pre_receipts=r,
            **extra(arm, j, r, changed),
        )
        known = rec["fixed_B"] + rec["receipt_B"] + rec["delta_B"]
        if rows is not None:
            assert sum(rr[0] for rr in rows) == k and p > last
            rec.update(predictor.predict(arm, p, switch, 12, rows))
            rec["pred_B"] = known + rec["predicted_payload_B"]
            rec["known_B"] = rec["pred_B"]
        else:
            rec.update(pred_B=None, predicted_payload_B=None, known_B=known)
        last = p
        yield rec
