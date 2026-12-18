"""Optional deployed fallback, using only visible records and generated text."""

import re

from .align import fields
from .panel import BRACKET

PRAISE = re.compile(
    r"(?:\[(?P<after>\d+)\](?:那道题|题|时|里|中|上|的时候|的题目|在){0,4}"
    r"(?:表现得?(?:很|非常|特别|十分)?(?:棒|好|出色|不错)|已经掌握|做对)"
    r"|做对(?:过|的|那道|题目|题){0,4}\[(?P<before>\d+)\])"
)


def inspect(public, text, length):
    head, card, _ = fields(public[1]["content"])
    current = head.splitlines()[1][1:-1]
    records = card["可引用历史"]
    visible = {r.splitlines()[0][1:-1] for r in records} - {current}
    good = {r.splitlines()[0][1:-1] for r in records if r.endswith("结果: 正确")} - {
        current
    }
    ids = set(BRACKET.findall(text)) - {current}
    praised = {m["after"] or m["before"] for m in PRAISE.finditer(text)}
    return {
        "limit": length >= 192 or not text.strip(),
        "off": bool(ids - visible),
        "praise_wrong": bool(praised & (visible - good)),
        "wrong": bool(ids & (visible - good)),
        "has_good": bool(ids & good),
    }


def risky(flags, length_only=False):
    return flags["limit"] or (
        not length_only and (flags["off"] or flags["praise_wrong"])
    )


def replace(first, second, length_only=False):
    return (
        risky(first, length_only)
        and not risky(second, length_only)
        and (not first["has_good"] or second["has_good"])
    )
