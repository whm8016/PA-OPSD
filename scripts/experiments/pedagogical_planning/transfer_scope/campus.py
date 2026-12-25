"""Continue *unsent* slots only, on the existing authorized ledger. No new request plan."""

import ctypes, os, sys, time, subprocess
from unittest.mock import patch
from pathlib import Path
import httpx
from openai import OpenAI
from ...opd_evolution_research.adaptive.review import campus_connection
from . import judge as j


def main():
    assert (
        sys.argv[1:] == ["send-unsent"]
        and not ctypes.windll.kernel32.GetConsoleWindow()
    )
    d = j.out
    assert j.load(d / "config.json")["code"] == j.sha(Path(j.__file__))
    assert j.tasks == j.load(d / "tasks.json") and j.plan == j.load(d / "plan.json")
    assert j.load(d / "authorization.json")["approved"] == "授权开发集，最多 175 次"
    files = d / "attempts"
    todo = [
        i
        for i in range(1, 175)
        if not (files / f"{i:03}.claim").exists()
        and not (files / f"{i:03}.score").exists()
    ]
    assert todo == list(range(7, 175))
    assert all(j.load(files / f"{i:03}.score")["ok"] is None for i in range(1, 7))
    assert len({(t["id"], t["index"], t["arm"]) for t in j.tasks}) == 174
    with (
        campus_connection(),
        httpx.Client(trust_env=False, follow_redirects=False, timeout=75) as client,
    ):
        assert client.head("https://myai.bupt.edu.cn/", timeout=10).status_code == 200
        orig = subprocess.run
        with patch(
            "subprocess.run",
            lambda *a, **kw: orig(*a, **kw, creationflags=subprocess.CREATE_NO_WINDOW),
        ):
            key = j.g.key()
        j.api = OpenAI(
            api_key=key, base_url=j.g.url, max_retries=0, timeout=75, http_client=client
        )
        j.save(
            d / "campus.json",
            dict(
                pid=os.getpid(),
                time=time.time(),
                slots=todo,
                code=j.sha(Path(__file__)),
            ),
        )
        first = j.call(todo[0])
        print("7", first, flush=True)
        if first is None:
            raise RuntimeError("first pending call failed")
        for i in todo[1:]:
            if j.stop.is_set():
                break
            ok = j.call(i)
            if not i % 5 or ok is None:
                print(i, ok, flush=True)
    j.save(
        d / "campus_done.json",
        dict(attempts=len(list(files.glob("*.claim"))), time=time.time()),
    )


if __name__ == "__main__":
    main()
