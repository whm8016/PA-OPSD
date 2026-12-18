"""Counterfactual display variants, strictly within each student's retrieved records."""

import copy
import hashlib
import json
import re

from .order import swap


def permute(row, seed):
    new = copy.deepcopy(row)
    public = new["public"][1]
    old = public["content"]
    head, tail = old.split("学情记录\n")
    raw, end = tail.split("\n预测诊断：")
    card = json.loads(raw)
    if json.dumps(card, ensure_ascii=False) != raw:
        raise ValueError("noncanonical card")
    history = card["可引用历史"]

    def key(i):
        return hashlib.sha256(f"order-v1/{seed}/{row['id']}/{i}".encode()).digest()

    order = sorted(range(len(history)), key=key)
    card["可引用历史"] = [history[i] for i in order]
    public["content"] = (
        head
        + "学情记录\n"
        + json.dumps(card, ensure_ascii=False)
        + "\n预测诊断："
        + end
    )
    teacher = new["teacher"][1]
    if not teacher["content"].startswith(old):
        raise ValueError("teacher prefix")
    teacher["content"] = public["content"] + teacher["content"][len(old) :]
    twin, edit = swap(new)
    new.update(order=order, twin=twin["public"] if edit else None, edit=edit)
    return new


def digit_positions(tok, tokens, current):
    # Use original token indices, never re-encode a generated string.
    text = tok.decode(tokens)
    positions = []
    digit = {tok.encode(str(i), add_special_tokens=False)[0]: str(i) for i in range(10)}
    found = list(re.finditer(r"\[([0-9]+)\]", text))
    if not found:
        return []
    # Qwen may merge punctuation with '['. Check every match using a cumulative prefix.
    cursor = 0
    for m in found:
        target = text[: m.start(1)]
        while cursor < len(tokens) and len(tok.decode(tokens[:cursor])) < len(target):
            cursor += 1
        if tok.decode(tokens[:cursor]) != target:
            raise ValueError("unaligned [")
        ix = list(range(cursor, cursor + len(m[1])))
        if "".join(digit.get(tokens[j], "") for j in ix) != m[1]:
            raise ValueError("expected one token per digit")
        if m[1] != current:
            positions.extend(ix)
        cursor += len(m[1])
    return positions
