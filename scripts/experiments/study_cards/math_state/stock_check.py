"""Candidate single-step signed changes. Unknown is preferable to an invented party."""

from dataclasses import dataclass, asdict
import re
from .common import data, lines, checked, dump, BASE, KNOWN, sha
from .containment import grams, match
from .extension import adjust
from .structure import extract

UNIT = r"千克|公斤|人|件|块|只|本|颗|张|个|根|支|元|枚|吨|页|斤|条|辆|棵|箱|米|朵|套|把|名|桶|粒|瓶|袋"
AMOUNT = rf"(?P<n>[1-9]\d*)(?P<unit>{UNIT})"
# Let a name match only when another mention of both names can be found in the stem.
SPECIAL = r"(?:[甲乙丙丁ABCD上下]|第[一二三四1234]个?)(?:班|队|组|筐|盒子|箱|层|堆|桶|车间|仓库|区|学校|厂|袋)?"
OWNER = rf"(?:{SPECIAL}|小[\u4e00-\u9fff]|[\u4e00-\u9fff]老师|[\u4e00-\u9fff]{{2,3}})"
GIFT = re.compile(
    rf"(?P<a>{OWNER})(?<!送)(?<!交)(?<!转)(?:(?:拿出|取出){AMOUNT}[^,.;]{{0,5}})?(?:送给|转给|交给|给)了?(?P<b>{OWNER})"
)
DIRECT = re.compile(
    rf"(?P<a>{OWNER})(?:送给|转给|交给|给)了?{AMOUNT}给(?P<b>{OWNER})(?<!后)(?=后|[,.;]|之|$)"
)
MOVE = re.compile(
    rf"从(?P<a>{SPECIAL})[^,.;]{{0,5}}?(?:取出|拿出|调出|抽出|拿|抽|调|移){AMOUNT}[^,.;]{{0,4}}?(?:放到|放入|放进|移到|调到|转入|给|到)(?P<b>{SPECIAL})"
)
GIVEN = re.compile(rf"(?:^|[,.;:])(?:如果|假如|现在|若|又)?再给(?P<b>{OWNER}){AMOUNT}")
TAKE = re.compile(
    rf"(?:拿走|取走|移走|卖掉|卖出|运走|运出|吃掉|用去|剪去|剪掉)(?:了)?{AMOUNT}"
)
ARRIVE = re.compile(
    rf"(?:(?:又|再)(?:买了|买来|放进|放入|添上|运进|运来)|运进|放回)(?:了)?{AMOUNT}"
)
STOP = re.compile(
    r"每[人辆只天个名分钟]|各分得|分给每|平均分|图\]|[如看]图|运费|最多能|最少能|不同的?分法|每桶|给出|给定|排列|概率|方案|车速|每小时|每分钟|速度|方阵|小数点|三角形|正方形"
)
ACT = re.compile(
    r"给|拿走|取走|移走|卖掉|卖出|运走|运出|吃掉|用去|剪去|剪掉|取出|拿出|移到|运进|放回|转入|放入|放进|调入|调出|增加|减少|买来|买了|添上|抽出|放到|用掉|多买|吃了"
)
SCOPE = re.compile(
    r"共有|一共|总数|相同|一样多|个数|的数量|书架|仓库|存书|书柜|剩下|原来|还有|现有|原有|现在有|还剩|两[个筐箱班层组队]|堆|这时|这两|水池|甲.{1,15}乙"
)


@dataclass(frozen=True)
class Statement:
    action: str
    left: str
    right: str
    value: int
    unit: str
    quote: str

    def record(self):
        if self.action == "T":
            assert self.left and self.right and self.left != self.right
            delta = [-self.value, self.value]
        else:
            delta = [self.value if self.action == "I" else -self.value]
        return dict(**asdict(self), changes=delta, total_delta=sum(delta))


def party(name, s):
    if re.search(
        "现在|如果|再给|拿出|^给|若|这时|来|了|把|从|有|中|^再|^数|后|^和|^将", name
    ):
        return False
    return bool(re.fullmatch(SPECIAL, name)) or s.count(name) >= 2


def unique(s, start, end):
    rest = s[:start] + "," + s[end:]
    # Descriptions of the initial total are not a second purchase.
    rest = re.sub(r"(?:买来|买了)(?=[^,;.]{0,22}(?:共|相同))", "", rest)
    rest = re.sub(r"(?:买来|买了)(?=[^\d,;.]{1,8}(?:个|件|本|张)[,.;])", "", rest)
    return not ACT.search(rest)


def parse(s):
    if STOP.search(s) or not SCOPE.search(s):
        return
    # Find each possible start. This avoids swallowing an adverb as the giver.
    options = set()
    for pattern in (MOVE, DIRECT, GIFT):
        for start in range(len(s)):
            m = pattern.match(s, start)
            if not m:
                continue
            a, b = m["a"], m["b"]
            if a == b or not party(a, s) or not party(b, s):
                continue
            n, unit, end = m["n"], m["unit"], m.end()
            if not n:
                tail = re.match(AMOUNT, s[end:])
                if not tail:
                    continue
                n, unit, end = tail["n"], tail["unit"], end + tail.end()
            if unique(s, start, end):
                options.add(Statement("T", a, b, int(n), unit, s[start:end]))
    if options:
        return next(iter(options)) if len(options) == 1 else None
    for pattern, kind in ((GIVEN, "I"), (TAKE, "O"), (ARRIVE, "I")):
        m = pattern.search(s)
        if not m or not unique(s, m.start(), m.end()):
            continue
        if kind == "O" and re.search(
            "放到|给|交到|另一|借给|还给|送到|装入|搬到", s[m.end() :]
        ):
            continue
        recipient = m.groupdict().get("b", "")
        if recipient and not party(recipient, s):
            continue
        return Statement(kind, "", recipient, int(m["n"]), m["unit"], m[0].strip(",;."))


def run(out, inventory, freeze, history, second):
    rows = data.read_jsonl(checked(inventory, "items.jsonl"))
    groups = data.read_json(checked(history, "clusters.json"))
    observed = set(KNOWN)
    for folder, file in (
        (inventory, "review.jsonl"),
        (second, "review.jsonl"),
        (freeze, "audit_only_certificates.jsonl"),
    ):
        observed.update(r["q"] for r in data.read_jsonl(checked(folder, file)))
    blocked = {groups[q]["cluster"] for q in observed}
    seen = [grams(r["body"]) for r in rows if r["q"] in observed]
    picked = []
    for r in sorted(rows, key=lambda x: sha("stock-1218/" + x["q"])):
        c = groups[r["q"]]
        if r["group"] != "flow" or c["split"] != "audit" or c["cluster"] in blocked:
            continue
        g = grams(r["body"])
        if any(match(g, b) for b in seen):
            continue
        picked.append(dict(q=r["q"], body=r["body"]))
        blocked.add(c["cluster"])
        seen.append(g)
    chosen = picked[:36]
    predictions = []
    for r in chosen:
        s = r["body"]
        v = parse(s)
        if v:
            assert v.quote in s
        predictions.append(
            dict(
                q=r["q"],
                baseline=extract(s).flow,
                extension=adjust(s).flow,
                candidate=v.record() if v else None,
            )
        )
    lines(out / "review.jsonl", chosen)
    lines(out / "predictions.jsonl", predictions)
    dump(
        out / "lock.json",
        dict(
            eligible=len(picked),
            n=len(chosen),
            rule=data.digest(BASE / "守恒核对约定.md"),
            modules={
                k: data.digest(out / "code" / (k + ".py"))
                for k in ("stock_check", "extension", "structure", "containment")
            },
        ),
    )
    print("eligible", len(picked), "selected", len(chosen))
