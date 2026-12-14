import json

from scripts.experiments.diagnosis_probe import blind_teaching, evidence_sft


def test_evidence_uses_only_strictly_earlier_terminal_tag_and_observed_outcomes():
    def event(qid, day, tag, outcome):
        return f'[{qid}]\n知识点: 广类, {tag}\n时间: 2020-01-{day:02d}T09:00:00\n结果: {outcome}'

    current = event(7, 9, '小数加法', '错误')
    history = [event(1, 3, '其他', '正确'), event(2, 4, '小数加法', '正确'),
               event(3, 5, '小数加法', '错误'), event(4, 6, '小数加法', '未知'),
               event(5, 7, '小数加法', '正确'), event(6, 9, '小数加法', '错误')]
    reasons, positions = evidence_sft.reasons(history, current)
    assert positions == [2, 4]
    assert '[3]（2020-01-05T09:00:00）错误' in reasons['history']
    assert '[5]（2020-01-07T09:00:00）正确' in reasons['history']
    assert '[7]' in reasons['current'] and '[3]' not in reasons['current']
    assert evidence_sft.reasons(history[-1:], current)[1] == []


def test_invalid_or_misattributed_blind_quotes():
    assert blind_teaching.parse_rating('{', 'length', ['', '']) == (None, 'invalid', {})
    value = {'quote': '先找底边', 'action': 'yes', 'math': 'yes', 'executable': 'yes',
             'leak': 'no', 'history': 'none', 'basis': '给出了可执行的任务'}
    raw = json.dumps({'A': value, 'B': value})
    parsed, status, checks = blind_teaching.parse_rating(raw, 'stop', ['先找底边，再检查垂直。', ''])
    assert status == 'ok' and parsed['A'] == value
    assert checks == {'A': True, 'B': False}
