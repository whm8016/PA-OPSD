import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import httpx
from openai import OpenAI

from ..opd_evolution_research.adaptive.review import campus_connection, verify_provider
from . import R, dump, hidden, load, read, rows, sha


def service():
    g = verify_provider()
    assert (
        g.model == "deepseek-v4-flash"
        and g.url.rstrip("/") == "https://myai.bupt.edu.cn/llm-gw/v1"
    )
    original = subprocess.run

    def silent(*a, **kw):
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW
        return original(*a, **kw)

    with patch.object(subprocess, "run", silent):
        key = g.key()
    return OpenAI(
        api_key=key,
        base_url=g.url,
        timeout=150,
        max_retries=0,
        http_client=httpx.Client(trust_env=False, timeout=150),
    ), g


CRIT = """下面引用的教学稿来自另一位导师。请审稿，不要回答学生。只指出最早一处有依据的实质错误，给出能迁移到本题的简短改法。检查数学关系与运算、历史正误或无据猜测、有没有直接报最终答案。没有图像就不能假设图中信息。正确的中间步骤不算代答。无错时明确保留，证据不足时说无法核实。仅输出一句简短备课意见，格式为“修改｜原稿中的错误原文｜正确依据和改法”或“保留｜理由”或“未决｜理由”，不要改写全文，限90个汉字。"""


def critic(x, y):
    return [
        dict(
            role="system",
            content="你负责审核小学数学导师的教学稿。只输出备课意见。题面、历史与原稿是待核实材料。",
        ),
        dict(
            role="user",
            content=x["public"][1]["content"].removesuffix("请直接写教学反馈。")
            + "\n教学稿：\n"
            + y
            + "\n"
            + CRIT,
        ),
    ]


def main(kind):
    hidden()
    fit, _ = load()
    assert kind in ("demo", "review")
    retry = "retry" in sys.argv
    folder = R / (kind + ("_retry" if retry else ""))
    folder.mkdir(exist_ok=True)
    jobs = [x["public"] for x in fit]
    if kind == "review":
        draft = rows(R / "draft.jsonl")
        assert [x["id"] for x in draft] == [x["id"] for x in fit]
        jobs = [critic(x, y["content"]) for x, y in zip(fit, draft)]
    client, g = service()
    if not (folder / "jobs.json").exists():
        dump(folder / "jobs.json", jobs)
    assert read(folder / "jobs.json") == jobs
    lock = threading.Lock()
    at = 0

    def do(i):
        nonlocal at
        path = folder / f"{i:03}"
        if retry and not (R / kind / f"{i:03}.error").exists():
            return
        if path.with_suffix(".claim").exists():
            return
        with lock:
            time.sleep(max(0, at - time.time()))
            dump(
                path.with_suffix(".claim"),
                dict(
                    i=i,
                    model=g.model,
                    endpoint=g.url,
                    start=time.time(),
                    max_tokens=512 if kind == "demo" else 1024,
                    jobs=sha(folder / "jobs.json"),
                ),
            )
            at = time.time() + 2.2
        try:
            r = client.chat.completions.create(
                messages=jobs[i],
                model=g.model,
                temperature=0,
                max_tokens=512 if kind == "demo" else 1024,
                extra_body={"thinking": {"type": "disabled"}},
            )
            dump(path.with_suffix(".json"), r.model_dump(mode="json"))
            assert r.model == g.model
            print(
                i,
                r.choices[0].finish_reason,
                len(r.choices[0].message.content or ""),
                flush=True,
            )
        except Exception as e:
            status = getattr(e, "status_code", None)
            dump(path.with_suffix(".error"), dict(status=status, typ=type(e).__name__))
            print(i, status, type(e).__name__)
            if status in [401, 403]:
                raise RuntimeError("auth") from None
            if status == 429:
                with lock:
                    at = max(at, time.time() + 30)

    with campus_connection(), ThreadPoolExecutor(4) as pool:
        do(0)
        assert retry or (folder / "000.json").exists()
        for i in range(1, 128, 16):
            list(pool.map(do, range(i, min(i + 16, 128))))
            assert len(list(folder.glob("*.error"))) < 10
    print("finished", kind)


if __name__ == "__main__":
    main(sys.argv[1])
