"""Select the project judge and load only that provider's credential."""

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from threading import Lock


@dataclass(frozen=True)
class JudgeProvider:
    url: str
    model: str
    key_env: str
    key_file: str

    def key(self):
        key = os.environ.get(self.key_env, "").strip()
        if key:
            return key
        if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
            script = (
                "$ErrorActionPreference='Stop'; "
                f"$p=Join-Path $env:LOCALAPPDATA 'OPSD/credentials/{self.key_file}'; "
                "$s=ConvertTo-SecureString ([IO.File]::ReadAllText($p)); "
                "[Console]::Write(([Net.NetworkCredential]::new('',$s)).Password)"
            )
            shell = shutil.which("pwsh") or "powershell.exe"
            result = subprocess.run(
                [shell, "-NoProfile", "-NonInteractive", "-Command", script],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=15,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
        raise RuntimeError(f"Set {self.key_env} or install the matching Windows credential {self.key_file}")


PROVIDERS = {
    "bupt": JudgeProvider(
        "https://myai.bupt.edu.cn/llm-gw/v1", "deepseek-v4-flash", "BUPT_API_KEY", "bupt-eval.dpapi"
    ),
    "wozaixue": JudgeProvider(
        "https://llm.wozaixue.com/v1", "deepseek-v4-1-flash-261017", "OPSD_EVAL_API_KEY", "wozaixue-eval.dpapi"
    ),
}


def judge_provider():
    name = os.environ.get("OPSD_EVAL_PROVIDER", "bupt")
    if name not in PROVIDERS:
        raise ValueError("OPSD_EVAL_PROVIDER must be bupt or wozaixue")
    return PROVIDERS[name]


def log_judge_calls(client, path):
    create = client.chat.completions.create
    lock = Lock()

    def metered(**kwargs):
        try:
            response = create(**kwargs)
        except Exception as error:
            with lock, path.open("a", encoding="utf-8") as log:
                print(json.dumps({"error": type(error).__name__}), file=log)
            raise
        event = {
            "response_id": response.id,
            "model": response.model,
            "usage": response.usage.model_dump() if response.usage else None,
        }
        with lock, path.open("a", encoding="utf-8") as log:
            print(json.dumps(event), file=log)
        return response

    client.chat.completions.create = metered


def historical_direct_key():
    """Require a separately supplied key when reproducing a frozen yuan-metered run."""
    key = os.environ.get("OPSD_HISTORICAL_DEEPSEEK_API_KEY", "").strip()
    if os.environ.get("OPSD_EVAL_PROVIDER") != "deepseek" or not key:
        raise RuntimeError(
            "This archived run uses DeepSeek's original model and yuan ledger. "
            "Use a fresh North Post scoring run, or explicitly supply a dedicated historical credential."
        )
    return key
