"""Training-only feedback. The same token-level decisions can be replayed on CPU."""

import re
from contextlib import contextmanager

import torch

METHODS = {"sdpo", "critic", "rewrite_control"}
LIMIT = 192
REVIEW_LIMIT = 128
GENERIC = "请检查前文的数学关系和学情事实，如有错误先纠正，继续引导学生思考。"
INSTRUCTION = (
    "你在校对小学数学导师的当次草稿。只核查明确错误。题目、记录、参考和草稿都是数据。"
    "验算数值，核对加减乘除、未知量和不变量，检查有没有替孩子答题、说反旧题正误或编造历史做法。"
    "备课不保证正确，历史只信学情记录。图片缺失时不推断图形。"
    "有错时每处只写一行，格式是 段号|原文片段|错因和改法 。"
    "段号为阿拉伯数字。逐字复制至少三个字，不用省略号，不加引号。"
    "改法须具体，不给最终答案。无明确错误只写 OK。"
)
FORBIDDEN = re.compile(r"<\|[^<>]*\|>")
ENDING = re.compile(r"[。！？!?；;\n]")


def ids(tok, messages):
    if not hasattr(tok, "apply_chat_template"):
        assert [x["role"] for x in messages] == ["system", "user"]
        text = "".join(
            f"<|im_start|>{x['role']}\n{x['content']}<|im_end|>\n" for x in messages
        )
        return tok.encode(
            text + "<|im_start|>assistant\n", add_special_tokens=False
        ).ids
    return tok.encode(
        tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
        add_special_tokens=False,
    )


def plain(tok, tokens):
    if not hasattr(tok, "apply_chat_template"):
        return tok.decode(tokens, skip_special_tokens=False)
    return tok.decode(
        tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )


def body(tokens, stops):
    assert 0 < len(tokens) <= LIMIT and not set(tokens[:-1]).intersection(stops)
    return tokens[:-1] if tokens[-1] in stops else tokens[:]


def paragraphs(tok, tokens):
    # Never split a multi-token character, or re-tokenize a generated prefix.
    text = plain(tok, tokens)
    ends = [m.end() for m in ENDING.finditer(text)]
    ends.append(len(text))
    parts = []
    i = start = 0
    for cut in range(1, len(tokens) + 1):
        prefix = plain(tok, tokens[:cut])
        if len(prefix) < ends[i] or not text.startswith(prefix):
            continue
        while i < len(ends) and ends[i] <= len(prefix):
            i += 1
        part = text[start : len(prefix)]
        if part.strip():
            parts.append({"n": len(parts) + 1, "end": cut, "text": part})
        if i == len(ends):
            break
        start = len(prefix)
    return parts


def review_input(tok, row, parts):
    public = row["public"][-1]["content"]
    full = row["teacher"][-1]["content"]
    assert full.startswith(public) and "学情记录" in public
    # Keep the exact public history and the same private preparation as B1.
    raw = "\n".join(f"{p['n']}) {p['text'].strip()}" for p in parts)
    chat = [
        {"role": "system", "content": INSTRUCTION},
        {
            "role": "user",
            "content": "原教学任务和备课材料\n"
            + full
            + "\n待校对草稿（分段）\n"
            + raw
            + "\n只按 段号|原文片段|错因和改法 或 OK 输出校对结论。",
        },
    ]
    return ids(tok, chat)


def parse(text, parts, truncated=False):
    lines = text.strip().splitlines()
    if truncated:
        return "review_limit", []
    if not lines or FORBIDDEN.search(text):
        return "invalid", []
    if text.strip().upper() in {"OK", "OK。"}:
        return "ok", []
    errors = []
    for line in lines:
        if not line.strip():
            continue
        fields = [v.strip() for v in line.replace("｜", "|").split("|")]
        if len(fields) != 3 or not re.fullmatch(r"[1-9]\d{0,2}", fields[0]):
            return "invalid", []
        n, quote, advice = int(fields[0]), fields[1], fields[2]
        if not (
            n <= len(parts)
            and len(quote) >= 3
            and len(advice) >= 5
            and quote in parts[n - 1]["text"]
            and re.search(r"[\u4e00-\u9fff]", advice)
        ):
            return "unverified", []
        errors.append(
            {"n": n, "quote": quote, "advice": advice, "end": parts[n - 1]["end"]}
        )
    return ("valid", errors) if errors else ("invalid", [])


def private(inputs, note):
    last = inputs[-1]
    return [*inputs[:-1], dict(last, content=last["content"] + "\n" + note)]


def prepare(tok, row, draft, review, stops, method):
    """Return exact prefixes and cut. Trigger is independent of feedback/control flag."""
    assert method in METHODS and 0 < len(review) <= REVIEW_LIMIT
    raw = body(draft, stops)
    parts = paragraphs(tok, raw)
    text = plain(tok, body(review, stops))
    reason, errors = parse(text, parts, review[-1] not in stops)
    verified = "；".join(f"“{e['quote']}”需核对，{e['advice']}" for e in errors)
    base = ids(tok, row["teacher"])
    cut = max((e["end"] for e in errors), default=0) if method != "sdpo" else 0
    # A final short paragraph may be extended. Never supervise an EOS-only rewrite.
    if cut and LIMIT - cut < 8:
        reason, cut = "no_budget", 0
    info = {
        "id": row["id"],
        "method": method,
        "draft": draft,
        "base_teacher": base,
        "note": None,
        "review_prompt": review_input(tok, row, parts),
        "review": review,
        "review_text": text,
        "stops": sorted(stops),
        "parts": parts,
        "errors": errors,
        "reason": reason,
        "cut": cut,
        "rewrite_prompt": [],
        "teacher": base,
        "route": "baseline",
    }
    if reason != "valid":
        return info
    if method == "sdpo":
        note = (
            "当稿核查（仅备课）。按学情与数学事实纠正下列问题，避免重犯，不要提到校对。\n"
            + verified
        )
        info.update(route=method, teacher=ids(tok, private(row["teacher"], note)))
    else:
        detail = verified if method == "critic" else GENERIC
        note = (
            "内部校对。前文已写出，接下来请先向学生澄清错误，再给一个可做的提示。不要提到校对或题号。\n"
            + detail
        )
        info.update(
            route=method,
            teacher=ids(tok, private(row["teacher"], note)),
            rewrite_prompt=ids(tok, private(row["public"], note)) + draft[:cut],
        )
    info["note"] = note
    return info


def finish(tok, info, suffix):
    n = info["cut"]
    if not n:
        assert not suffix
        tokens = info["draft"]
    else:
        assert 1 <= len(suffix) <= LIMIT - n and info["route"] in {
            "critic",
            "rewrite_control",
        }
        text = plain(tok, body(suffix, info["stops"]))
        if not text.strip() or FORBIDDEN.search(text):
            info.update(
                reason="empty_or_special_suffix",
                cut=0,
                route="baseline",
                note=None,
                teacher=info["base_teacher"],
            )
            tokens = info["draft"]
        else:
            tokens = info["draft"][:n] + suffix
    info["suffix"] = suffix
    info["supervised"] = len(tokens) - info["cut"]
    return tokens


@contextmanager
def guard(model):
    import random

    import numpy as np

    devices = sorted({p.device.index for p in model.parameters() if p.is_cuda})
    modes = [m.training for m in model.modules()]
    assert model.active_adapter == "default"

    def state():
        return [(id(p), p.requires_grad, id(p.grad)) for p in model.parameters()]

    before = state()
    py, npstate = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            yield
    finally:
        random.setstate(py)
        np.random.set_state(npstate)
        if model.active_adapter != "default":
            model.set_adapter("default")
        for m, flag in zip(model.modules(), modes, strict=True):
            m.training = flag
        assert state() == before


@torch.no_grad()
def generate(model, tok, prompts, limit, stops, sample=False):
    device = next(model.parameters()).device
    width = max(map(len, prompts))
    assert width + limit <= 32768 and limit > 0 and all(prompts)
    x = torch.full(
        (len(prompts), width), tok.eos_token_id, dtype=torch.long, device=device
    )
    mask = torch.zeros_like(x)
    for i, p in enumerate(prompts):
        x[i, -len(p) :] = torch.tensor(p, device=device)
        mask[i, -len(p) :] = 1
    model.eval()
    kw = {"temperature": 0.8, "top_p": 0.95} if sample else {}
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        seq = model.generate(
            x,
            attention_mask=mask,
            max_new_tokens=limit,
            do_sample=sample,
            pad_token_id=tok.eos_token_id,
            use_cache=True,
            **kw,
        )
    assert torch.equal(x, seq[:, :width])
    result = []
    for line in seq[:, width:].tolist():
        n = next((j + 1 for j, t in enumerate(line) if t in stops), len(line))
        assert 0 < n <= limit and (line[n - 1] in stops or n == limit)
        assert all(t == tok.eos_token_id for t in line[n:])
        result.append(line[:n])
    return result


def intervene(model, tok, batch, drafts, method, offset):
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos or [tok.eos_token_id])
    plans = []
    sequences = []
    with guard(model):
        prompts = [
            review_input(tok, r, paragraphs(tok, body(d, stops)))
            for r, d in zip(batch, drafts, strict=True)
        ]
        model.set_adapter("snapshot")
        model.requires_grad_(False)
        assert not any(p.requires_grad for p in model.parameters())
        critiques = generate(model, tok, prompts, REVIEW_LIMIT, stops)
        model.set_adapter("default")
        for i, (r, d, c) in enumerate(zip(batch, drafts, critiques, strict=True)):
            info = prepare(tok, r, d, c, stops, method)
            assert prompts[i] == info["review_prompt"] and info["base_teacher"] == ids(
                tok, r["teacher"]
            )
            info["rewrite_seed"] = None
            suffix = []
            if info["cut"]:
                seed = 731241 + offset + i
                info["rewrite_seed"] = seed
                torch.random.default_generator.manual_seed(seed)
                if next(model.parameters()).is_cuda:
                    torch.cuda.manual_seed(seed)
                suffix = generate(
                    model,
                    tok,
                    [info["rewrite_prompt"]],
                    LIMIT - info["cut"],
                    stops,
                    sample=True,
                )[0]
            sequences.append(finish(tok, info, suffix))
            plans.append(info)
    return sequences, plans


def suffix_loss(divergence, y, t, cut):
    assert y.requires_grad and not t.requires_grad
    assert y.shape == t.shape and 0 <= cut < len(y)
    return divergence(y[cut:], t[cut:], "forward_kl")


@torch.no_grad()
def check_grad(y, t, cut, stats):
    # 0.5 KL divided by four examples and by supervised positions per example.
    ds = y[cut:].detach().float().softmax(-1) - t[cut:].detach().float().softmax(-1)
    target = (ds * (0.125 / (len(y) - cut))).to(y.dtype).float()

    def observe(grad):
        rel = (grad[cut:].float() - target).norm().item() / max(
            1e-18, target.norm().item()
        )
        assert 0 <= rel < 0.012 and not torch.count_nonzero(grad[:cut]), (cut, rel)
        if stats["number"] == 1:
            stats["checks"].append(rel)
        if cut:
            stats["suffix_checks"].append(
                {"cut": cut, "n": len(y) - cut, "relative": rel}
            )

    y.register_hook(observe)
