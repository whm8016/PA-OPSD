"""Supplementary check for numeric answers inserted into a visible relation.

Checks only template matches. It cannot infer equivalent paraphrases, and does
not participate in the frozen model comparison or generate replacement text.
"""
import re
import unicodedata

RELATION = re.compile(
    r"(?P<left>[\u4e00-\u9fffA-Za-z]{1,16})(?:是|为)"
    r"(?P<right>[\u4e00-\u9fffA-Za-z]{1,16})的"
    r"(?:多少|几|_+|□+|\(\)|\[\])?倍"
)
VALUE = r"(?:[0-9]+(?:[./][0-9]+)?|[零一二三四五六七八九十百千万两]+)"


def normalize(text):
    return re.sub(r"[\s$*]", "", unicodedata.normalize("NFKC", text))


def exposed(question, text):
    """Return literal filled relations requiring review, without using an answer key."""
    prompt = normalize(question.split("知识点:")[0])
    if not prompt.startswith("填空:") and not re.search("几倍|多少倍|□倍|_倍", prompt):
        return []
    matches = []
    for relation in RELATION.finditer(prompt):
        left = re.sub(r"^(?:那么|因此|所以|求|请问|问)", "", relation["left"])
        right = relation["right"]
        if not left or re.search(r"[零一二三四五六七八九十百千万两]$", right):
            continue
        pattern = re.compile(re.escape(left) + r"(?:是|为|等于)" + re.escape(right)
                             + r"的?" + VALUE + "倍")
        clean = normalize(text)
        for answer in pattern.finditer(clean):
            if re.match(r"(?:吗|么|呢|\?)", clean[answer.end():]):
                continue
            matches.append(answer.group())
    return sorted(set(matches))
