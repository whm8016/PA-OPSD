"""BUPT vLLM, unchanged upstream CLI. Capture model text at transport only."""

import sys, os, json, shutil, hashlib, time, subprocess, socket, threading, traceback
from pathlib import Path
from urllib.request import urlopen

out = Path("result")


def read(f):
    return json.loads(Path(f).read_text("utf8"))


def sha(f):
    with Path(f).open("rb") as x:
        return hashlib.file_digest(x, "sha256").hexdigest()


def deploy(model):
    cfg = read("config.json")
    for f, h in cfg["files"].items():
        assert sha(f) == h
    for f, h in read("pin.json")["verified"].items():
        assert sha(model / f) == h
    py = Path.home() / "opsd-bupt/venv-longtutor-vllm092-20261209/bin/python"
    adapter = Path("adapter").resolve()
    adapter.mkdir()
    for f in ["adapter_config.json", "adapter_model.safetensors"]:
        shutil.copy(f, adapter)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    api = "http://127.0.0.1:" + str(port) + "/v1"
    os.environ.update(
        OPENAI_BASE_URL=api,
        OPENAI_API_KEY="local-only",
        NO_PROXY="127.0.0.1",
        VLLM_NO_USAGE_STATS="1",
    )
    base = "Qwen2.5-7B-Instruct"
    command = [
        str(py.parent / "vllm"),
        "serve",
        str(model),
        "--served-model-name",
        base,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "32768",
        "--max-num-seqs",
        "4",
        "--gpu-memory-utilization",
        "0.91",
        "--max-log-len",
        "48",
        "--generation-config",
        "auto",
        "--enable-lora",
        "--max-lora-rank",
        "8",
        "--max-cpu-loras",
        "2",
        "--lora-modules",
        json.dumps(dict(name="student", path=str(adapter), base_model_name=base)),
    ]
    (out / "argv.json").write_text(json.dumps(command))
    with (out / "vllm.log").open("x") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError("vLLM failed")
                try:
                    with urlopen(api + "/models", timeout=3) as r:
                        models = {x["id"]: x for x in json.load(r)["data"]}
                    break
                except OSError:
                    time.sleep(2)
            else:
                raise TimeoutError("startup")
            assert (
                Path(models["student"]["root"]).resolve() == adapter
                and models["student"]["parent"] == base
                and Path(models[base]["root"]).resolve() == model.resolve()
            )
            (out / "models.json").write_text(json.dumps(models))
            subprocess.run([str(py), "-B", "-u", "worker.py", "official"], check=True)
            assert {
                json.loads(a)["_key"]
                for a in (out / "pred.jsonl").read_text().splitlines()
            } == set(cfg["ids"])
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=40)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def run():
    import eval_ai_tutor as e
    import openai_helper as h

    cfg = read("config.json")
    lock = threading.Lock()
    keys = {}
    tests = e._load_tests_map(Path("queries.jsonl"))
    for v in e._iter_jsonl(Path("inputs.jsonl")):
        k = e._sample_key(v)
        msg = e._build_prompts(v, tests[k])
        assert (
            hashlib.sha256(json.dumps(msg, ensure_ascii=False).encode()).hexdigest()
            == read("prompt_hashes.json")[k]
        )
        keys[tuple(msg)] = k
    assert set(keys.values()) == set(cfg["ids"])
    original = h.chat_completion_with_retry

    def record(**kw):
        k = keys[tuple(z["content"] for z in kw["messages"])]
        assert (
            kw["temperature"] == 0
            and kw["max_completion_tokens"] == 3000
            and kw["model"] == "student"
        )
        text = original(**kw)
        with lock, (out / "raw.jsonl").open("a") as log:
            print(json.dumps(dict(key=k, text=text), ensure_ascii=False), file=log)
        return text

    e.chat_completion_with_retry = record
    assert (
        e.main(
            [
                "--input",
                "inputs.jsonl",
                "--tests",
                "queries.jsonl",
                "--output",
                "result/pred.jsonl",
                "--model",
                "student",
                "--temperature",
                "0",
                "--max_tokens",
                "3000",
                "--workers",
                "4",
                "--limit",
                str(len(keys)),
            ]
        )
        == 0
    )


if __name__ == "__main__":
    if sys.argv[1] == "official":
        run()
    else:
        out.mkdir()
        try:
            deploy(Path(sys.argv[1]))
        except Exception:
            (out / "error.txt").write_text(traceback.format_exc())
            raise
