"""Score a student's sampled next tokens with an independent frozen checkpoint."""

import hashlib
import json

import torch
from accelerate import cpu_offload
from transformers import AutoModelForCausalLM, AutoTokenizer

from .train import response_logits

RELEASE_REVISION = "db2b934bb6894d801842f24d4dda5ece5a7f1072"
MANIFEST_SHA = "e2a25f08644d535fc32e9be74a6de2b9fbac37d19152c3438ad07a26184b3ba4"


def verify_release(path, manifest_path):
    manifest = json.loads(manifest_path.read_bytes())
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != MANIFEST_SHA:
        raise ValueError("unexpected TutorRL release manifest")
    for name, meta in manifest.items():
        digest = hashlib.sha256() if meta["sha256"] else hashlib.sha1()
        if not meta["sha256"]:
            digest.update(f"blob {meta['size']}\0".encode())
        with (path / name).open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != (meta["sha256"] or meta["blob"]):
            raise ValueError("TutorRL release file mismatch: " + name)


def digest_state(weights):
    digest = hashlib.sha256()
    for name, value in sorted(weights.items()):
        digest.update(name.encode())
        for chunk in value.detach().reshape(-1).split(2**20):
            digest.update(chunk.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class StrongTeacher:
    def __init__(self, path, manifest_path, student_tokenizer, student, device):
        verify_release(path, manifest_path)
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if self.tokenizer.get_vocab() != student_tokenizer.get_vocab():
            raise ValueError("teacher and student token ID maps differ")
        if self.tokenizer.eos_token_id != student_tokenizer.eos_token_id:
            raise ValueError("teacher and student EOS IDs differ")
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                path, local_files_only=True, torch_dtype=student.dtype
            )
            .requires_grad_(False)
            .eval()
        )
        if self.model.config.vocab_size != student.config.vocab_size:
            raise ValueError("teacher and student output dimensions differ")
        # Keep one CPU master copy. Accelerate streams individual layers onto the GPU.
        self.weights = self.model.state_dict()
        self.before = digest_state(self.weights)
        if self.device.type == "cuda":
            cpu_offload(
                self.model, execution_device=self.device, state_dict=self.weights
            )
        self.first = None
        self.calls = 0

    @torch.no_grad()
    def score(self, prefix, tail):
        logits = response_logits(self.model, prefix, tail, input_device=self.device)
        if self.first is None:
            self.first = (prefix.copy(), tail.copy(), logits.detach().cpu())
        self.calls += 1
        return logits

    @torch.no_grad()
    def verify(self):
        if self.first is None or any(
            p.grad is not None for p in self.model.parameters()
        ):
            raise RuntimeError(
                "missing external teacher forward or unexpected gradient"
            )
        prefix, tail, expected = self.first
        current = response_logits(self.model, prefix, tail, input_device=self.device)
        difference = (current.cpu() - expected).abs().max().item()
        after = digest_state(self.weights)
        if self.before != after or difference != 0:
            raise RuntimeError("external teacher weights or fixed-input logits changed")
        return {
            "repo": "eth-nlped/TutorRL-7B",
            "revision": RELEASE_REVISION,
            "weights_sha256": after,
            "repeat_logit_max_abs": difference,
            "calls": self.calls,
        }
