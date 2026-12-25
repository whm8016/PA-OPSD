"""Review historical outcomes in a generated reply. Never feed checks into ranking.

Caller supplies the same already time-bounded history as the harness. Positions
are 1-based. An outcome verdict is scoped to a located attempt, not to the
accuracy of the entire reply, the student's solution method or mastery.
"""
import re
import unicodedata

from .official_implicit import explicit, fields, mask


_PAST = re.compile(r"之前|那道|那题|上次|上回|以前|最近|先前|曾经|前面|原先|还记得|刚才|过去|刚刚|做过|答过|早些|天前|那次")
_DAY = re.compile(r"(?:(\d{4})年)?(\d{1,2})月(\d{1,2})[日号]")
_TIME = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")
_RESULT = re.compile(
    r"(?P<neg>并没有|没有|并未|并不是|不是|没能|没|未)?"
    r"(?:(?:做|答|算|选|解)(?:得|的)?(?:是)?(?P<a>不正确|不对|正确|错误|对|错)"
    r"|(?:作答|回答|结果|答案|那道题|那题)(?:是|为|得|的)?(?P<b>不正确|不对|正确|错误|对的|错的))"
)
_DOUBT = re.compile(r"会不会|是不是|有没有|如果|假如|要是|万一|可能|不一定|好像|或许|似乎|是否|记不清|不确定|猜测|不代表|不等于|不能说")
_NOW = re.compile(r"(?:但|而|不过|可)?(?:这一次|这次|这道新题|现在|今天这题|当前题|本题)|[，,]这道题")


def _normal(s):
    s = re.sub(r"question_\d+-image_\d+", "", s)
    return re.sub(r"[^一-龥a-z0-9+×÷=*/.-]", "", unicodedata.normalize("NFKC", s).lower())


def _stem(raw):
    body = raw.split("知识点:")[0].split("\n", 1)[-1].split(":", 1)[-1]
    return _normal(body)


def _result(sentence):
    """Return an asserted outcome, None for no claim, or '?' to abstain."""
    values = set()
    for m in _RESULT.finditer(sentence):
        lead, tail = sentence[:m.start()], sentence[m.end():]
        if (_DOUBT.search(sentence[:m.end()]) or re.match(r"(?:了|过|的)?(?:吗|么|没|没有|了没|吧|了吗|了么)", tail)
                or re.search(r"(?:没|并非|不|未|别|不能|不会|应该|要|能|可以|希望|请|一定|假设)$", lead)
                or re.search(r"没有.*过$|不想|不敢|并非|不是说", lead)
                or re.search(r"(?:[吗么吧]|对不对|是不是)[？?]?$", tail)
                or re.fullmatch(r"(?:了|的|过)?(?:这道题)?[？?]", mask(tail))
                or re.search(r"(?:小明|小红|老师|他|她|我|别人)$", lead)
                or re.match(r"(?:了)?(?:第一步|这一步|其中|部分|一半|几个|[一二三四五六七八九\d]+道)", tail)):
            return "?"
        token = m["a"] or m["b"]
        correct = token in {"对", "对的", "正确"}
        if m["neg"]:
            correct = not correct
        values.add("正确" if correct else "错误")
    if len(values) > 1:
        return "?"
    return next(iter(values), None)


def _locate(sentence, current, events, citations):
    """Filter by ID/date and unique stem overlap before reading any outcome."""
    lead = unicodedata.normalize("NFKC", sentence)
    day, clock = _DAY.search(lead), _TIME.search(lead)
    ago = re.search(r"(\d+)天前", lead)
    dated = bool(day or clock or ago)
    query = _normal(mask(sentence))
    # Require a distinctive literal phrase. A date by itself is not enough.
    width = 4 if dated else 6
    grams = {query[i:i+width] for i in range(len(query)-width+1)}
    matches = []
    for i, f, stem in events:
        dt = f["date"]
        if citations and f["qid"] not in citations:
            continue
        if day and ((day[1] and int(day[1]) != dt.year)
                    or (dt.month, dt.day) != (int(day[2]), int(day[3]))):
            continue
        if clock and (dt.hour, dt.minute) != (int(clock[1]), int(clock[2])):
            continue
        if ago and (current["date"].date() - dt.date()).days != int(ago[1]):
            continue
        word = ""
        if not citations:
            # Do not use an answer claim to resolve a tie, even when only
            # one of the possible events is shown to the writer.
            for j in range(len(stem)-width+1):
                w = stem[j:j+width]
                if w not in grams:
                    continue
                while j+len(w) < len(stem) and stem[j:j+len(w)+1] in query:
                    w = stem[j:j+len(w)+1]
                if len(w) > len(word):
                    word = w
                if len(word) >= 12:
                    break
            if not word:
                continue
        matches.append(dict(pos=i, q=f["qid"], result=f["result"], time=str(dt), word=word, tags=[]))
    if len(matches) > 1 and not citations:
        # A partial word in another question must not defeat a long quotation.
        best = max(len(e["word"]) for e in matches)
        if best >= 10:
            matches = [e for e in matches if len(e["word"]) >= best - 2]
    return matches


def inspect(text, cur, h, positions, primary=None):
    """Compatible with official_implicit.inspect; abstentions are not passes."""
    current = fields(cur)
    visible = set(positions)
    main = set(visible if primary is None else primary)
    events = [(i, fields(raw), _stem(raw)) for i, raw in enumerate(h, 1)]
    shown = {f["qid"] for i, f, _ in events if i in visible}
    events = [(i, f, stem) for i, f, stem in events if f["qid"] != current["qid"]]
    citations = explicit(text) - {current["qid"]}
    details, links, hints, conflicts = [], {}, {}, set()
    for part in re.findall(r"[^。！？!?\n；;]+[？?]?", text):
        ids = explicit(part) - {current["qid"]}
        if not (ids or _PAST.search(part) or _DAY.search(part)):
            continue
        # Avoid attributing the result of the current problem to a past one.
        cue = _PAST.search(part)
        start = cue.start() if cue else 0
        boundary = _NOW.search(part, start)
        scope = part[:boundary.start()] if boundary else part
        # Never attach the polarity in one clause to an ID in another.
        hits = _locate(scope, current, events, ids) if ids.issubset(explicit(scope)) else []
        outcome = _result(scope)
        if len(hits) != 1 or len(ids) > 1:
            verdict = "uncertain"
            hints.update({e["pos"]: e for e in hits})
        else:
            e = hits[0]
            links[e["pos"]] = e
            if outcome == "?" or e["result"] not in {"正确", "错误"}:
                verdict = "uncertain"
            elif outcome is None:
                verdict = "no_outcome"
            elif outcome == e["result"]:
                verdict = "consistent"
            else:
                verdict = "conflict"
                conflicts.add(e["q"])
        details.append(dict(scope=scope, positions=[e["pos"] for e in hits], outcome=outcome, verdict=verdict))
    verdicts = {r["verdict"] for r in details}
    verdict = next((v for v in ("conflict", "uncertain", "consistent", "no_outcome") if v in verdicts),
                   "no_reference")
    return dict(status="明示题号" if citations else "候选可定位" if links else "多解或弱线索" if details else "无具体引用线索",
                explicit=sorted(citations), lead=text[:135], links=list(links.values()), hints=list(hints.values()),
                conflict=sorted(conflicts), outside=sorted((citations | {e["q"] for e in links.values()}) - shown),
                outside_positions=sorted(set(links) - visible), supported_positions=sorted(set(links) & main),
                unsupported_duration=bool(re.search(r"算得很快|用时|秒就|速度很快", text)),
                verdict=verdict, details=details, review_only=True)
