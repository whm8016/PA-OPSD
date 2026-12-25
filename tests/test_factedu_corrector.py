import json
import pytest
from scripts.experiments.factedu import corrector, critic, duo, rewrite
from scripts.experiments.factedu.answer_slots import exposed


def test_answer_inside_multi_part_problem():
    q = "填空: （1）梨是苹果的倍（2）一共有几个？"
    assert exposed(q, "梨是苹果的3倍。") == ["梨是苹果的3倍"]
    assert not exposed(q, "苹果是梨的3倍。")
    assert not exposed(q, "梨是苹果的3倍吗？")
    assert not exposed("填空: 梨是苹果的3倍，梨有几个？", "梨是苹果的3倍。")


@pytest.fixture
def row():
    return dict(qid="900", time="2025-01-03", question="计算7+3",
                demo="你上次很快就做对了。", notes="你很擅长加法。",
                strategy="Retrieval Practice", history=[
                    {"id": "600", "question": "8+2", "time": "2025-01-02", "correct": True}])


def graph(label):
    return json.dumps({role: [["一道加法", "H1", label, "按记录核查"]]
                       for role in critic.ROLES}, ensure_ascii=False)


def proposal():
    return json.dumps(dict(event="H1", title="8加2", bridge="两道题都要把两个数合起来。",
                           body="从7开始再往后数3步，第一步到几？",
                           plan="先问从7往后数一步，是几？"), ensure_ascii=False)


def test_new_student_no_reference_data(row):
    answers = iter([graph("?"), proposal(), graph("+")])
    calls = []
    def complete(messages):
        calls.append(json.loads(messages[1]["content"]))
        return next(answers)
    result = corrector.correct(row, complete)
    assert result["eligible_for_review"]
    assert calls[0]["demo"] == row["demo"]
    assert calls[1]["issues"]["demo"][0][2] == "?"
    assert "答对了" in calls[2]["demo"]
    assert "记录[600]" in calls[2]["notes"]
    assert set(calls[2]) == {"demo", "notes", "evidence"}
    assert calls[2]["evidence"] == calls[0]["evidence"]


def test_switch_record_changes_both_roles(row):
    row["history"][0]["correct"] = False
    pair = rewrite.parse(row, proposal())
    assert "答错了" in pair["demo"] and "答错" in pair["notes"]
    row["history"][0]["correct"] = None
    pair = rewrite.parse(row, proposal())
    assert "做过" in pair["demo"] and "仅引用题意" in pair["notes"]


def test_missing_key_cannot_be_created(row):
    with pytest.raises(ValueError):
        rewrite.parse(row, proposal().replace("H1", "H9"))
    with pytest.raises(ValueError):
        critic.read_graph(row, graph("+").replace("H1", "H9"))


def test_multi_event_link_requires_every_event(row):
    value = graph("-").replace("H1", "T,H1")
    assert critic.read_graph(row, value)["demo"][0][1] == "T,H1"
    with pytest.raises(ValueError):
        critic.read_graph(row, value.replace("T,H1", "T,H1,H9"))


def test_pair_cannot_borrow_history(row):
    left, right = dict(row, i=1), dict(row, i=2, history=[])
    group = duo.groups([left, right], set())[0]
    payload = {"X": json.loads(graph("+").replace("H1", "XH1")),
               "Y": json.loads(graph("+").replace("H1", "YT"))}
    assert duo.parse(group, json.dumps(payload))["1"]["demo"][0][1] == "H1"
    for key in ("XH1", "YH1", "YT,XH1", "YT,H1"):
        with pytest.raises(ValueError):
            duo.parse(group, json.dumps(payload).replace("YT", key))


def test_tied_time_fails_before_call(row):
    row["history"][0]["time"] = row["time"]
    with pytest.raises(ValueError):
        corrector.correct(row, lambda _: pytest.fail("no network"))


def test_teacher_failure_rejects_whole_pair(row):
    bad = json.loads(graph("+"))
    bad["notes"].append(["猜测其能力", "T", "?", "无证据"])
    answers = iter([graph("-"), proposal(), json.dumps(bad)])
    result = corrector.correct(row, lambda _: next(answers))
    assert result["checks"]["notes"]["improved"]
    assert not result["eligible_for_review"]
