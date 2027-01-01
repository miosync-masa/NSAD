"""Transport only non-database artifacts; no hostname or private output paths."""

import json, hashlib, zipfile, sys
from pathlib import Path

d = Path(sys.argv[1])
include = []
for f in sorted(d.rglob("*")):
    if (
        not f.is_file()
        or f.is_symlink()
        or any(p.startswith(".") for p in f.relative_to(d).parts)
    ):
        continue
    if f.suffix in {".csv", ".json", ".html"} or f.name in (
        "filesystem.txt",
        "order.txt",
        "versions.txt",
    ):
        include.append(f)
s = d / "SHA256SUMS"
s.write_text(
    "".join(
        hashlib.sha256(f.read_bytes()).hexdigest() + "  " + str(f.relative_to(d)) + "\n"
        for f in include
    )
)
p = d.with_name(d.name + "-results.zip")
with zipfile.ZipFile(p, "x", compression=zipfile.ZIP_DEFLATED) as z:
    for f in include + [s]:
        z.write(f, f.relative_to(d))
print("data ZIP", p.name, len(include), "files before SHA256SUMS")
