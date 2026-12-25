"""CPU-only model setup. No remote code, no transfer of questions."""
from pathlib import Path
from hashlib import sha256
import requests

REV = "7999e1d3359715c523056ef9478215996d62a620"
MODEL = Path("data/models/bge-small-zh-v1.5-" + REV[:8])
CHECK = "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026"
URL = "https://huggingface.co/BAAI/bge-small-zh-v1.5/resolve/" + REV + "/"

if __name__ == "__main__":
    MODEL.mkdir(exist_ok=True)
    for name in ["config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "vocab.txt", "README.md", "model.safetensors"]:
        r = requests.get(URL + name, timeout=(15, 90))
        print(name, r.status_code, len(r.content), sha256(r.content).hexdigest(), flush=True)
        if not r.ok or (name == "model.safetensors" and sha256(r.content).hexdigest() != CHECK):
            raise RuntimeError(name)
        (MODEL / name).open("xb").write(r.content)
