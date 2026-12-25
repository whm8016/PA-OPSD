"""Two independent verification items in one transport envelope."""
import json
import re
from . import critic

PREFIXES = ("X", "Y")
RULES = """本次有两份相互独立的输入X和Y，逐一执行以下规则，不得跨人引用。证据编号有前缀，X只用XT、XH1等，Y只用YT、YH1等。判题时必须带前缀，不关联另一人的经历。最后输出一个JSON对象，严格为{"X":{"demo":[...],"notes":[...]},"Y":{"demo":[...],"notes":[...]}}。每个子对象遵循下面的要求。"""


def groups(rows, single):
    """The assignment depends only on order, never on an accepted or failed label."""
    free = [r for r in rows if r["i"] not in single]
    middle = len(free) // 2
    if len(free) % 2:
        raise ValueError("odd-sized remainder")
    return [{"i": a["i"], "members": [a, b]}
            for a, b in zip(free[:middle], free[middle:], strict=True)]


def prepare(group, candidates):
    payload = {}
    for prefix, row in zip(PREFIXES, group["members"], strict=True):
        msg = critic.critique(row, candidates[row["i"]])
        obj = json.loads(msg[1]["content"])
        obj["evidence"] = {prefix + key: value for key, value in obj["evidence"].items()}
        payload[prefix] = obj
    return critic.messages(RULES + "\n" + critic.CRITIC + "\n" + RULES, payload)


def parse(group, raw):
    data = json.loads(raw)
    if not isinstance(data, dict) or set(data) != set(PREFIXES):
        raise ValueError("pair keys")
    output = {}
    for prefix, row in zip(PREFIXES, group["members"], strict=True):
        graph = data[prefix]
        if not isinstance(graph, dict):
            raise ValueError("missing graph")
        for atoms in graph.values():
            if not isinstance(atoms, list):
                raise ValueError("missing atoms")
            for a in atoms:
                if not isinstance(a, list) or len(a) != 4 or not isinstance(a[1], str):
                    raise ValueError("malformed atom")
                keys = re.split(r"\s*[,，、;；+&/]\s*", a[1].strip())
                if not all(key.startswith(prefix) for key in keys):
                    raise ValueError("missing learner identifier")
                a[1] = ",".join(key[1:] for key in keys)
        output[str(row["i"])] = critic.read_graph(row, json.dumps(graph))
    return output
