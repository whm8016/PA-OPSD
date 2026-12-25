"""Stage, attest and recover deterministic continuation runs, one short gate per arm."""
import re
import shutil
import sys

from . import CFG, DEV, FIT, HERE, OLD, R, START, TEACHER, UUID, dump, lines, read, rows, sha, verify_plan
from .run import parent, queued, status


def device(job):
    from .rejoin import NAME, GPU, gate
    if NAME.fullmatch(job.name):
        gate()
        return GPU
    from . import UUID as first
    return first


def cohort(arm):
    data = rows(FIT)
    if arm in ("equal", "control"):
        return data
    if arm=="experience":
        raise ValueError("No independently confirmed experience has been admitted for a slow update.")
    from .feedback import add_notes
    return add_notes(data, arm)


def package(job, arm, short):
    plan = verify_plan()
    assert arm in plan["arms"] or (arm=="control" and job.name.startswith("deskcontrol_"))
    p = job/"payload"
    p.mkdir(parents=True)
    for name in ("gpu.py","deterministic.py","code.zip","dev.jsonl"):
        shutil.copyfile(OLD/"payload"/name, p/name)
    shutil.copyfile(OLD/"payload/learn.py", p/"original.py")
    shutil.copyfile(HERE/"learn.py", p/"learn.py")
    if arm in ("equal", "control"):
        shutil.copyfile(FIT, p/"fit.jsonl")
    else:
        shutil.copyfile(HERE/"window.py", p/"window.py")
        lines(p/"fit.jsonl", cohort(arm))
    for path in p.glob("*.py"):
        compile(path.read_text("utf8"), path.name, "exec")
    # 'b' is the archived engine's continuation dispatch key, 'key' is the actual arm.
    cfg = dict(key=arm, arm="b", deterministic=True, opening_multiplier=3 if arm=="control" else 1, smoke=short,
               start=START, config=CFG, teacher=TEACHER, uuid=device(job), plan=sha(R/"plan.json"),
               sha={f.name:sha(f) for f in sorted(p.iterdir())})
    dump(p/"bind.json", cfg)
    return cfg


def validate_inputs(job):
    p = job/"payload"
    b = read(p/"bind.json")
    assert b["plan"] == sha(R/"plan.json")
    if b["key"]=="control":
        assert job.name.startswith("deskcontrol_") and b["opening_multiplier"]==3
    else:
        assert b["opening_multiplier"]==1 and b["key"] in read(R/"plan.json")["arms"]
    assert b["start"] == START and b["config"] == CFG and b["teacher"] == TEACHER
    assert b["deterministic"] and b["uuid"] == device(job) and b["arm"] == "b"
    assert all(sha(p/f)==h for f,h in b["sha"].items())
    assert set(b["sha"]) == {f.name for f in p.iterdir()} - {"bind.json","launch.sh"}
    assert sha(p/"dev.jsonl")==sha(DEV) and rows(p/"fit.jsonl")==cohort(b["key"])
    assert sha(p/"original.py")==sha(OLD/"payload/learn.py")
    assert all(sha(p/k)==sha(OLD/"payload"/k) for k in ("code.zip","gpu.py","deterministic.py"))
    if b["key"] in ("equal","control"):
        assert sha(p/"fit.jsonl") == sha(FIT)
    else:
        assert all(all(a[k]==z[k] for k in ("public","id","content","prediction")) for a,z in
                   zip(rows(p/"fit.jsonl"), rows(FIT), strict=True))
    return b


def submit(ctl, job, command, limit):
    s = ctl.ship
    dest = s.WHERE + "/" + job.name
    p = job/"payload"
    assert re.fullmatch(r"[a-z0-9_]+", job.name) and UUID in command
    assert UUID == device(job) == read(p/"bind.json")["uuid"]
    if not (job/"launched.json").exists():
        assert not (job/"send.tgz").exists() and not (job/"device.json").exists()
        online = status(ctl)
        s.ssh(s.identity() + f"test ! -e {dest}")
        dump(job/"device.json", dict(**online, uuid=UUID, bind=sha(p/"bind.json")))
        assert queued(job, p, command, limit, wait_card=UUID) == dest
    launched = read(job/"launched.json")
    assert launched["command"]==command and launched["remote"]==dest and launched["sha"]==sha(job/"send.tgz")
    assert read(job/"device.json")["bind"]==sha(p/"bind.json")
    script=(p/"launch.sh").read_text("utf8")
    assert script.count("flock ")==3 and "AUTO_POWEROFF=0" in script and "shutdown" not in script
    assert script.count(".math_teacher_1218_"+UUID+".lock")==1 and script.count("experiment-"+UUID+".lock")==1
    print(job.name, "submitted", flush=True)
    if not (job/"returned.json").exists():
        s.collect(job,dest,limit+14900)


def run(ctl, name):
    from .verify import verify
    arm, phase, run_id = re.fullmatch(r"(equal|feedback|local|experience)_(smoke|fit)([0-9]{2})",name).groups()
    if arm in ("feedback","local"):
        from .probe import verify as check_probe
        assert any(check_probe(p)["forward"]==128 for p in sorted(R.glob("*probe_fit[0-9][0-9]"))
                   if (p/"verified.json").exists())
    short = phase=="smoke"
    job=R/name
    if not job.exists():
        package(job,arm,short)
    b=validate_inputs(job)
    assert b["key"]==arm and b["smoke"]==short
    if not short:
        pilot=R/(arm+"_smoke"+run_id)
        assert verify(pilot)["steps"]==1 and validate_inputs(pilot)==dict(b,smoke=True)
    s=ctl.ship
    cmd=f"env OPSD_EXPECTED_CARD={UUID} {s.PY} -B -u deterministic.py {s.MODEL} {parent} {ctl.adapter}"
    submit(ctl,job,cmd,7200)
    print("verified", name, verify(job), flush=True)


def main(ctl, op, names):
    if op == "run":
        for name in names:
            run(ctl,name)
    elif op == "finish":
        from .finish import finish
        finish(ctl,*names)
    elif op=="probe":
        from .probe import execute
        execute(ctl,op,names)
    elif op in ("fast","readout"):
        raise ValueError("Use main24.desk for the frozen local trial and main24.readout for offline reading.")
    else:
        raise ValueError(op)


if __name__ == "__main__":
    raise SystemExit("Use the hidden main24.start launcher.")
