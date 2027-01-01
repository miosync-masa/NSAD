"""Check packaged evidence and emit separate results-only and full reproducibility archives."""

from pathlib import Path
import hashlib, json, sys, csv, zipfile, collections, shutil
from html.parser import HTMLParser

base = Path(__file__).resolve().parent.parent
kit = base / "kit"
d = base / "data"
publish = Path(sys.argv[1])


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def verify():
    a = json.loads((d / "decision.json").read_text())
    assert a["first_difference"] is None and not a["unpaired"]
    assert not any(
        (e.name.endswith(".failure") or e.is_symlink()) for e in d.rglob("*")
    )
    assert a["controls"]["large_checkpoints"] == [49, 3]
    assert a["controls"]["crashes"] == 4 and a["controls"]["byte_boundary"] == [
        [1, 1],
        [2, 2],
    ]
    groups = {}
    for order in d.glob("*/order.txt"):
        group = order.parent.name
        runs = json.loads(order.read_text())
        count = 0
        for spec, n, arms in runs:
            for arm in arms:
                f = order.parent / (spec["case"] + f"-{n:02d}-" + arm + ".json")
                cp = json.loads(f.read_text())
                assert cp["first_difference"] is None and cp["arm"] == arm
                if arm != "A0":
                    assert cp["actual_sha"] == cp["cuts_sha"] and cp["commits"] == len(
                        cp["series"]
                    )
                    assert cp["ops"] + cp["pre"] == cp["series"][-1]["p"]
                    assert cp["series"][-1]["K"] == cp["final_K"]
                count += 1
        assert count == len(list(order.parent.glob("*.json")))
        groups[group] = count
    assert sum(groups.values()) == a["arm_count"]
    assert sum(1 for _ in open(d / "points.csv")) == a["cut_count"] + 1
    assert sum(1 for _ in open(d / "trials.csv")) == a["arm_count"] + 1
    assert set(groups) == set(
        "base grid sweep refine confI confK confN slab detail large long mixed gapI gapN gapK large8 long8 precision".split()
    )
    assert not a["correctness"]["arms_with_mismatch"]

    class Check(HTMLParser):
        def __init__(self):
            super().__init__()
            self.tags = collections.Counter()

        def handle_starttag(self, tag, attrs):
            self.tags[tag] += 1
            if tag == "a":
                assert (d / dict(attrs)["href"]).is_file()

    q = Check()
    q.feed((d / "report.html").read_text())
    q.close()
    assert q.tags["svg"] >= 12 and q.tags["table"] >= 12 and q.tags["script"] == 0
    print(
        "verified",
        groups,
        a["arm_count"],
        a["cut_count"],
        q.tags["svg"],
        q.tags["table"],
    )
    assert (
        sha(kit / "NSAD-C2-80fe8fa8.zip")
        == "ee756b98a0a79861b67b54749e5d21136b3738b5c11ee7ffbfab884357dbf52e"
    )


def writezip(target, files):
    members = {p.relative_to(base).as_posix(): p for p in sorted(files)}
    sums = "".join(sha(p) + "  " + name + "\n" for name, p in members.items())
    with zipfile.ZipFile(
        target, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as z:
        for name, p in members.items():
            z.write(p, name)
        z.writestr("SHA256SUMS", sums)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for row in z.read("SHA256SUMS").decode().splitlines():
            sig, f = row.split("  ", 1)
            assert hashlib.sha256(z.read(f)).hexdigest() == sig
        print(target.name, len(members), target.stat().st_size, sha(target))


def safe(p):
    return (
        p.is_file()
        and not p.is_symlink()
        and not any(
            x.startswith(".") or x == "__pycache__" for x in p.relative_to(base).parts
        )
    )


verify()
publish.mkdir(exist_ok=False)
allfiles = [p for tree in (kit, d) for p in tree.rglob("*") if safe(p)]
writezip(publish / "NSAD-C25-reproduce.zip", allfiles)
writezip(
    publish / "C25-tables.zip",
    [p for p in d.iterdir() if safe(p) and p.suffix in (".html", ".csv", ".json")],
)
for x in (
    "report.html",
    "decision.json",
    "endpoints.csv",
    "verified_brackets.csv",
    "fullcheck.json",
    "pre.json",
):
    shutil.copy2(d / x, publish / x)
for x in ("METHODS.md", "RUNS.md"):
    shutil.copy2(kit / x, publish / x)
(publish / "SHA256SUMS").write_text(
    "".join(sha(p) + "  " + p.name + "\n" for p in sorted(publish.iterdir()))
)
