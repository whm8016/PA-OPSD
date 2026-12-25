import json
from scripts.experiments.paper21.display import preview
def test_record_bound_to_session_and_time():
    def example(history):
        return {'public':[{},dict(content='当前题\n[12]\n时间: 2021-01-02\n学情记录\n'+json.dumps({'可引用历史':history})+'\n预测诊断')]}
    row='[13]\n填空: 5+2\n知识点: 加法\n时间: 2021-01-01\n结果: 错误'
    x=example([row])
    assert preview(x,'13')==('ok',dict(title='你之前做过这道题',question='填空: 5+2',outcome='当时没答对'))
    for key in ['12','14','13你做对了',None,13,'[13]']:
        assert preview(x,key)[1] is None
    for rows in [[],[row,row],[row.replace('01-01','01-02')],[row.replace('01-01','02-02')],[row.replace('错误','未知')],[row.replace('5+2','image_23')]]:
        assert preview(example(rows),'13')[1] is None
