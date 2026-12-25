"""Offline reproduction of dk_teacher128.inputs.validate for the GPU hand-off."""

import re

INTRO = "\n同题旧稿的审稿意见（仅检视同类问题，事实以题面和可引用历史为准，勿提审稿或照抄旧稿）\n"


def norm(s):
    return re.sub(r'[\s，。！？；：、,.:;“”「」‘’"\'\\$（）()【】\[\]]', "", s)


def validate(text, draft):
    parts = re.split("[｜|]", text, maxsplit=2)
    if len(parts) != 3 or parts[0].strip() != "修改":
        return False
    quote = norm(
        re.sub(r'^原稿(?:中的|中|的)?[：:]?\s*(?=[“「"‘])', "", parts[1].strip())
    )
    return bool(len(quote) >= 2 and quote in norm(draft) and parts[2].strip())


def qualify(text, draft, reason):
    if reason != "stop":
        return "length"
    if not text or "<|im_" in text or "<|endoftext|>" in text:
        return "invalid"
    kind = re.split("[｜|]", text, maxsplit=1)[0].strip()
    if kind == "修改":
        return "used" if validate(text, draft) else "unlocated"
    if kind == "保留":
        return "retain"
    if kind == "未决":
        return "abstain"
    return "invalid"


def redact(text):
    # Preserve the original recommendation including any remaining numbers.
    # This isolates literal quotation only, not all look-ahead information.
    left, delim, _, second, right = re.split("([｜|])", text, maxsplit=2)
    return left + delim + "（引文隐藏）" + second + right


def review_prompt(teacher, text):
    assert text
    return [teacher[0], dict(teacher[1], content=teacher[1]["content"] + INTRO + text)]


def additional_views(row, dk, own):
    chats = {}
    if dk:
        chats["dk_redacted"] = review_prompt(row["teacher"], redact(dk))
    if own:
        chats["self_open"] = review_prompt(row["teacher"], own)
        chats["self_redacted"] = review_prompt(row["teacher"], redact(own))
    return chats
