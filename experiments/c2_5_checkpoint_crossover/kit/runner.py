from measure import *
import itertools


def spec(name, n, k, bop, cap="bounded", kind="tag", pre=0, detail=False):
    return dict(
        case=name, n=n, k=k, bop=bop, cap=cap, kind=kind, pre=pre, detail=detail
    )


def suite(which):
    if which == "baseline":
        return [spec("anchor", 100000, 100000, 4096)]
    if which == "grid":
        return [
            spec("u" + str(i), 100000, 100000, i, "bounded" if i < 4096 else "raised")
            for i in (256, 1024, 4096, 100000)
        ]
    if which == "sweep":
        return [
            spec(f"k{k}_{i}", 100000, k, i)
            for k in (1, 1000, 10000, 50000)
            for i in (1024, 2048)
        ]
    if which == "mix":
        return [spec("mixed", 4096, 1024, 2048, kind="mix")]
    if which == "smoke":
        return [spec("smoke", 512, 512, 256)]
    if which == "detail":
        return [spec("detail", 100000, 100000, 4096, detail=True)]
    return json.loads(Path(which).read_text())


def planjobs(which, reps, arms):
    cases = suite(which)
    out = []
    for r in range(reps):
        for j, c in enumerate(cases):
            order = arms.split(",")
            if len(order) == 3 and reps >= 10:
                base = [
                    (0, 1, 2),
                    (2, 1, 0),
                    (1, 2, 0),
                    (0, 2, 1),
                    (2, 0, 1),
                    (1, 0, 2),
                ]
                order = [order[q] for q in base[(r + 2 * j) % 6]]
            elif len(order) == 4:
                order = [
                    order[i]
                    for i in [[0, 1, 3, 2], [2, 3, 1, 0], [3, 2, 0, 1], [1, 0, 2, 3]][
                        r % 4
                    ]
                ]
            else:
                if (r + j) % 2:
                    order.reverse()
                if len(order) == 3 and r % 3 == 2:
                    order = order[1:] + order[:1]
            out.append((c, r + 1, order))
    return out


def pair(c, r, seq, out, cpu):
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
    b = bundle()
    for idx, arm in enumerate(seq):
        label = c["case"] + f"-{r:02d}-" + arm
        target = out / (label + ".json")
        check(not target.exists(), "repeat")

        def run():
            with tempfile.TemporaryDirectory(dir=WORK) as base:
                result = trial(c, arm, r, idx + 1, Path(base), b)
            result.update(cpu=cpu, model=bundle_fp)
            target.write_text(json.dumps(result, separators=(",", ":")))
            print(
                label, round(result["ack_ns"] / 1e9, 4), result["commits"], flush=True
            )

        if sys.platform != "linux":
            import subprocess

            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    __file__,
                    "child",
                    json.dumps([c, r, seq, idx, str(out)]),
                ],
                check=True,
            )
        else:
            pid = os.fork()
            if pid == 0:
                try:
                    run()
                except BaseException:
                    (out / (label + ".failure")).write_text(traceback.format_exc())
                    traceback.print_exc()
                    os._exit(1)
                os._exit(0)
            check(os.waitpid(pid, 0)[1] == 0, label)


def runbatch(which, reps, arms, name, lanes):
    path = REPORT / name
    path.mkdir()
    jobs = planjobs(which, int(reps), arms)
    (path / "order.txt").write_text(json.dumps(jobs, indent=1))
    total = shutil.disk_usage(WORK).free
    print("START", name, total, len(jobs), time.time(), flush=True)
    if sys.platform != "linux":
        for x in jobs:
            pair(*x, path, None)
        return
    cpus = sorted(os.sched_getaffinity(0), reverse=True)[: int(lanes)]
    if (
        int(lanes) == 3
        and name != "base"
        and {1, 2, 4}.issubset(os.sched_getaffinity(0))
    ):
        cpus = [1, 2, 4]
    check(
        len(list(Path("/proc/self/task").iterdir())) == 1, "need single-thread parent"
    )

    kids = {}
    wait = list(jobs)
    failed = False
    while wait or kids:
        while cpus and wait and not failed:
            cpu = cpus.pop(0)
            x = wait.pop(0)
            pid = os.fork()
            if pid == 0:
                try:
                    pair(*x, path, cpu)
                except BaseException:
                    traceback.print_exc()
                    os._exit(1)
                os._exit(0)
            kids[pid] = cpu
        if not kids:
            break
        pid, status = os.wait()
        cpus.append(kids.pop(pid))
        if status:
            failed = True
    check(not failed, "failed group")
    print("END", name, time.time(), flush=True)


if __name__ == "__main__":
    bundle_fp = Engine(bundle()).get_identity_fingerprint()["composite_sha256"]
    if sys.argv[1] == "child":
        c, r, seq, idx, out = json.loads(sys.argv[2])
        arm = seq[idx]
        out = Path(out)
        label = c["case"] + f"-{r:02d}-" + arm
        with tempfile.TemporaryDirectory(dir=WORK) as base:
            result = trial(c, arm, r, idx + 1, Path(base), bundle())
        result.update(cpu=None, model=bundle_fp)
        (out / (label + ".json")).write_text(json.dumps(result, separators=(",", ":")))
    else:
        check(json.loads((REPORT / "pre.json").read_text())["pass"], "pre")
        for each in sys.argv[1:]:
            runbatch(*each.split(":"))
