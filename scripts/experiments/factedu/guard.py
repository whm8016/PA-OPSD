"""Conservative checks for Chinese LongTutor drafts, alongside semantic review.

Only a visible event can attest a result. The card never attests a learner's
method, speed or state. A warning needs review. Silence is no verdict.
"""

from fractions import Fraction
import re
import unicodedata


_INTRO = re.compile(r"你之前(答对了|答错了|做过)『[^』]+』这道题")
_EVENT = re.compile(r"\[(\d+)\]|(?:旧题|历史题|题号)[:#]?(\d+)")
_RESULT = re.compile(
    r"(?:『[^』]+』)?(?:这次|当次|那次|当时|该题|此题|你|学生|学习者|作答|结果|记录|为|是|[:(,]){0,8}"
    r"(?P<result>没[做答]对|[做答选][对错]|正确|错误)"
)
_CLAIMS = {
    "P 无记录的解题过程或速度": re.compile(
        r"(?:上次|之前|以前|那次|当时|曾经|那道题里?)(?:,?你|学生)?"
        r"(?:是用|用过|用了|画过|画了|列过|列了|列出|写出|先把|先算|靠的是|采用了|很快算)"
        r"|(?:你|学生)(?:当时|曾经)?(?:用过|用了|画过|画了|列过|列了|采用了|只花了)"
        r"|(?:很快|迅速|一下子就)算出(?:来)?了"
        r"|(?:你|学生)(?:上次|当时|之前)?用的(?:方法)?是"
    ),
    "P 无依据的具体错因": re.compile(
        r"(?:你|学生|这次|上次|本题)(?:这次|当时)?(?:错在|出错是因为|错因是|漏掉了|忘记了)"
        r"|(?:你的|学生的)?(?:错误原因|错因)(?:就是|是|为)你?"
    ),
    "S 无依据的能力判断": re.compile(
        r"(?:说明|可见|证明)(?:你|学生)(?:已经|还没|很|对[^,。;!?]{1,16})?"
        r"(?:会了|会用|掌握|学会|理解|熟悉|知道|懂|清楚|记住|有印象|熟练|很熟)"
        r"|(?:你|学生)(?:已经|早就|还没|还没有|熟练地?)(?:掌握|学会|理解了|记住了)"
        r"|(?:你|学生)(?:之前|过去)?(?:一直|经常|总是)(?:忘|搞混|混淆|算错|弄错|漏掉)"
    ),
    "A 明示答案": re.compile(
        r"(?:最终答案|正确答案|本题答案|答案|正确选项)(?:就是|是|选|为|:|=)"
        r"(?:选项|选)?(?:[A-D](?![A-Za-z])|[+\-−]?\d+(?:\.\d+)?)"
        r"|(?:所以|因此|直接|本题|这题)(?:应该|可以|就)?选(?:择)?[A-D](?![A-Za-z])"
    ),
}
_NEGATED = re.compile(r"(?:不要|不应|不得|勿|不能|不可|避免|无法|别|假设|如果|假如|若)[^,。;!?]{0,15}$")
_NUMBER = r"[+\-]?\d{1,8}(?:\.\d{1,6})?"
_EQUALITY = re.compile(
    rf"(?:^|[,:;。!?]|计算|算式|可得|得到|因为|所以)({_NUMBER})([+*/×÷\-])({_NUMBER})=({_NUMBER})"
    r"(?=$|[,;。!])"
)


def _history_warnings(text, row):
    # An unnumbered reference cannot prove which attempt the author meant.
    # Reject only results impossible for every visible attempt.
    for intro in _INTRO.finditer(text):
        known = {event["correct"] for event in row["history"]}
        if not known or (intro[1] != "做过" and (intro[1] == "答对了") not in known):
            yield f"H 可用记录不支持回顾 {intro[0]}"
    for match in _EVENT.finditer(text):
        qid = match[1] or match[2]
        if qid == str(row["qid"]) and not match[2] and not text[:match.start()].endswith("记录"):
            continue
        results = {event["correct"] for event in row["history"] if str(event["id"]) == qid}
        if not results:
            yield f"H 学情卡中无此旧题 {match[0]}"
            continue
        status = _RESULT.match(text, match.end())
        if not status:
            continue
        claim = status["result"]
        expected = claim == "正确" or (claim.endswith("对") and not claim.startswith("没"))
        if expected not in results:
            yield f"H 可用记录不支持正误 {text[match.start():status.end()]}"


def _math_warnings(text):
    # Match only complete numeric equations. No expression evaluation or floats.
    for match in _EQUALITY.finditer(text.replace("−", "-")):
        left, op, right, result = match.groups()
        x, y = Fraction(left), Fraction(right)
        if op in "/÷":
            if y == 0:
                yield f"M 除数为零 {match[0]}"
                continue
            value = x / y
        elif op in "×*":
            value = x * y
        elif op == "+":
            value = x + y
        else:
            value = x - y
        if value != Fraction(result):
            yield f"M 算式不成立 {match[0]}"


def _warnings(row, source):
    if not isinstance(source, str) or not source.strip():
        yield "U 材料缺失"
        return
    text = unicodedata.normalize("NFKC", source)
    text = re.sub(r"[\t $\x60]|[*]{2}", "", text).replace("\n", "。")
    if "<|" in text or "|>" in text:
        yield "U 含模型控制标记"
    yield from _history_warnings(text, row)
    for label, pattern in _CLAIMS.items():
        for match in pattern.finditer(text):
            if _NEGATED.search(text[:match.start()]):
                continue
            if re.match(r"[^,。;!]{0,24}(?:吗|么|呢|\?)", text[match.end():]):
                continue
            yield f"{label} {match[0]}"
    yield from _math_warnings(text)


def flags(row, candidate):
    """Return deduplicated, role-specific reasons for flagging a draft."""
    return {
        role: list(dict.fromkeys(_warnings(row, candidate.get(role))))
        for role in ("demo", "notes")
    }
