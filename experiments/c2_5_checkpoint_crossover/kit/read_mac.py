"""Verify and load a returned Mac results ZIP in a fresh folder without merging host data."""

import hashlib, json, zipfile, sys, subprocess, csv
from pathlib import Path


def require(x, why):
    if not x:
        raise ValueError(why)


def check(a):
    return hashlib.sha256(a).hexdigest()


kit = Path(__file__).resolve().parent
source, dest = map(Path, sys.argv[1:3])
ref = Path(sys.argv[3]) if len(sys.argv) > 3 else kit.parent / "data"
d = dest.resolve()
d.mkdir(mode=0o700)
with zipfile.ZipFile(source) as z:
    require(len(set(z.namelist())) == len(z.namelist()), "duplicate paths")
    require(
        sum(f.file_size for f in z.infolist()) < 100_000_000, "unexpected size for mac"
    )
    seen = set()
    for line in z.read("SHA256SUMS").decode("utf8").splitlines():
        sha, name = line.split("  ", 1)
        path = d / name
        require(
            name not in seen
            and path.resolve().is_relative_to(d)
            and not Path(name).is_absolute(),
            "path",
        )
        require(
            path.name in ("order.txt", "filesystem.txt")
            or path.suffix in (".json", ".csv", ".html"),
            "format",
        )
        seen.add(name)
        blob = z.read(name)
        require(check(blob) == sha, name)
        if path.suffix == ".json" or path.name in ("order.txt", "filesystem.txt"):
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(blob)
    require(seen == set(z.namelist()) - {"SHA256SUMS"}, "coverage")
env = json.loads((d / "environment.json").read_text())
old = json.loads((ref / "environment.json").read_text())
require(
    env["system"] == "Darwin" and "apfs" in (d / "filesystem.txt").read_text().lower(),
    "OS / FS",
)
require(
    env["source"] == old["source"] and env["sha256"] == old["sha256"], "fixed source"
)
require(json.loads((d / "pre.json").read_text())["pass"], "pre")
require(
    (d / "mixed" / "order.txt").exists() and (d / "base" / "order.txt").exists(),
    "full mac suite required",
)
for folder in (d / "base", d / "mixed"):
    for spec, r, arms in json.loads((folder / "order.txt").read_text()):
        require(
            r in (1, 2, 3) and len(arms) == (4 if folder.name == "base" else 3), "order"
        )
        for arm in arms:
            name = spec["case"] + f"-{r:02d}-" + arm + ".json"
            x = json.loads((folder / name).read_text())
            y = json.loads((ref / folder.name / name).read_text())
            for k in (
                "n",
                "k",
                "ops",
                "final_K",
                "bop",
                "cap",
                "commits",
                "cuts_sha",
                "actual_sha",
                "input_sha",
                "holds",
            ):
                require(x[k] == y[k], (name, k, "keep results separate"))
diff = {
    k: [old[k], env[k]]
    for k in (
        "python",
        "model",
        "local_fixture_sha256",
        "dependencies",
        "pragmas",
        "sqlite",
        "fs",
        "arch",
    )
    if old[k] != env[k]
}
(d / "environment_differences.json").write_text(json.dumps(diff, indent=1))
subprocess.run([sys.executable, str(kit / "results.py"), str(d)], check=True)
r = json.loads((d / "decision.json").read_text())
require(r["arm_count"] == 21 and not r["unpaired"], "incomplete")
subprocess.run([sys.executable, str(kit / "report.py"), str(d)], check=True)
print("Verified. Compare each OS separately. Environment differences:", list(diff))
