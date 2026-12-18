import json

from scripts.experiments.study_cards.grounded_opd.fallback import (
    inspect,
    replace,
    risky,
)


def test_recall_and_praise_are_distinct():
    records = {"可引用历史": ["[1]\n结果: 错误", "[2]\n结果: 正确"]}
    prompt = (
        "当前题\n[3]\n学情记录\n"
        + json.dumps(records, ensure_ascii=False)
        + "\n预测诊断：X"
    )
    public = [{}, {"content": prompt}]

    def check(text, n=55):
        return inspect(public, text, n)

    bad = check("[1]题里表现得很棒！请看看[3]。")
    review = check("[1]时也遇到了困难。")
    good = check("做对过[2]。")
    assert risky(bad) and not risky(review) and review["wrong"]
    assert replace(bad, good) and not replace(bad, good, True)
    assert risky(check("[99]")) and not risky(check("[3]"))
    assert not replace(check("[2]", 192), review)
    assert replace(check("[2]", 192), good, True)
    assert not replace(check(""), check("", 0))
    assert not replace(good, bad)
