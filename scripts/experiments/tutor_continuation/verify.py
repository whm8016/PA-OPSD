"""Independent end-to-end reconciliation from the archived public generations to the report table."""
from .plan import *
from .blind import collect
import json,re,math,hashlib
def run(o):
    o.mkdir()
    b=o.parent;records={}
    view=b/'view01/逐人核对.html'
    assert digest(view)==read(b/'view01/config.json')['sha']
    people=json.loads(view.read_text(encoding='utf8').split('id="data">')[1].split('</script>')[0])
    by={(t['set'],t['i']):t for t in people}
    assert len(by)==80
    for name,total in [('confirm',198),('dev',558)]:
        marks=read(b/(name+'_marks.json'))
        blind={r['j']:r for r in rows(b/('blind_'+name)/'blind.jsonl')}
        labels={(r['i'],r['arm']):r for r in rows(b/('score_'+name)/'items.jsonl')}
        summary=read(b/('score_'+name)/'summary.json')
        assert len(labels)==total and summary['labels']==digest(b/(name+'_marks.json'))
        assert len(marks)==len(blind)
        result={}
        for tag,t,v in collect(b,name):
            i=t['i'];x=labels[i,tag];a=by[name,i]['arms'][tag]
            assert v['content']==a['text']==blind[x['j']]['text']
            assert i==blind[x['j']]['i'] and x['key']==hashlib.sha256((t['id']+'\n'+a['text']).encode()).hexdigest()
            code,note=marks[str(x['j'])]
            assert a['code']==code.strip('+')==x['code'] and note==a['note']==x['note']
            ref=re.match(r'^小同学，之前的\[(\d+)\]你做(对|错)了。',a['text'])
            cur,good,bad=facts(t)
            ok=bool(ref and ref[1] in (good if ref[2]=='对' else bad))
            assert x['first']==ok
            joint=ok and a['code']=='O'
            assert a['joint']==x['joint']==joint and a['special']==(joint and '+' in code)
            result.setdefault(tag,{})[i]=joint
        for tag,rs in result.items():
            old=result['parent']
            bads=sorted(i for i in rs if old[i] and not rs[i])
            assert bads==sorted(summary['from_parent'][tag]['down'])
            assert sum(rs.values())==summary['summary'][tag]['joint']
            assert sum(by[name,i]['arms'][tag]['special'] for i in rs)==summary['summary'][tag]['substantive']
        records[name]=result
    rates=read(b/'question01/rates.json')['results']
    report=(b/'结果.md').read_text(encoding='utf8')
    table=[r for r in report.splitlines() if r.startswith('| ')][1:]
    assert len(table)==9
    for k,line in zip(records['dev'],table,strict=True):
        row=[s.strip() for s in line.split('|')][2:-1]
        ds=records['dev'][k];cs=records['confirm'][k]
        assert list(map(int,row[:4]))==[sum(cs.values()),sum(ds.values()),sum(by['dev',i]['arms'][k]['special'] for i in ds),
            sum(records['dev']['parent'][i] and not v for i,v in ds.items())]
        assert abs(float(row[-1].strip('%'))/100-rates[k]['rate'])<0.000051
    for f in [b/'结果.md',b/'审阅.md',b/'训练片段.md',S/'README.md']:
        for path in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf8')):
            if not path.startswith('http'):assert (f.parent/path).is_file(),path
    v=dict(people=len(people),rows=756,table=len(table),api=0,report=digest(b/'结果.md'),sha=digest(__file__))
    write(o/'verified.json',v);print(v)
if __name__=='__main__':run(Path(sys.argv[1]))
