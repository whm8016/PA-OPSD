from . import *
from ..clean420.verify import TOK,units
from ..study_cards.plan_a import train
from transformers import AutoTokenizer
from collections import Counter
from difflib import SequenceMatcher
import sys, time
def history(e,z):
    selected=[]
    for ref in z['refs']:
        t,=[t for t in e['events'] if t['id']==ref]
        assert t['delta_seconds']>0 and t['raw_index'] and t['id']!=e['qid']
        selected.append(t)
    assert len(set(z['refs']))==len(z['refs'])
    if re.search('(?:你(?:之前)?(?:做对|答对)|题你(?:做对|答对)|你都答对)',z['content']):
        assert any(t['correct'] for t in selected),e['i']
    return selected

def main(tag):
    d=edits();assert set(d)==set(range(1,421))
    tok=AutoTokenizer.from_pretrained(str(TOK),local_files_only=True)
    out=D/tag;out.mkdir()
    dump(out/'start.json',dict(tag=tag,at=time.time(),entry=sha(Path(__file__))))
    records=[]; targets=[]
    for i,(s,e,x) in enumerate(zip(S,V,X),1):
        z=d[i];c=z['content']; t=dict(s,content=c)
        chosen=history(e,z)
        old,short=e['token_lengths'][1:]
        assert not re.search(r'[\x00-\x09\x0b-\x1f]|\|>|<\||预测诊断|教学策略|学情卡|题号|刚才|刚刚',c)
        prompt,y=train.tokens_for(tok,t)
        p0,y0=train.tokens_for(tok,s)
        assert len(prompt)==e['token_lengths'][0] and prompt==p0 and len(y0)==old and y[-1]==tok.eos_token_id
        assert tok.decode(y[:-1],skip_special_tokens=False)==c and not set(y[:-1]) & set(tok.all_special_ids)
        chat=tok.apply_chat_template(t['public']+[dict(role='assistant',content=c)],tokenize=False)
        assert tok.encode(chat.rstrip('\n'),add_special_tokens=False)==prompt+y
        keep=sum(m.size for m in SequenceMatcher(None,x['raw'],c,autojunk=False).get_matching_blocks())
        records.append(dict(i=i,id=t['id'],qid=e['qid'],hash=textsha(c),panel=s['id'] in FIT,
                       lengths=[old,short,len(y)],refs=z['refs'],selected=chosen,chars=[keep,len(x['raw'])],
                       source=x['raw'],v1=x['final'],v2=c,edit=z['file'],over=abs(len(y)-old)>.2*old,first192=tok.decode(y[:192]) if len(y)>192 else c))
        targets.append(t)
    by={x['id']:x for x in targets}
    lines(out/'panel.jsonl',[by[k] for k in FIT])
    lines(out/'audit.jsonl',records)
    lines(out/'candidate.jsonl',targets)
    cfg=dict(panel=sha(out/'panel.jsonl'),audit=sha(out/'audit.jsonl'),candidate=sha(out/'candidate.jsonl'),
        patches={p.name:sha(p) for p in (D/'edits').glob('*.txt')},fit=sha(PAN),
        stats=[units([v['lengths'][k] for v in records]) for k in range(3)],
        historical=sum(bool(v['refs']) for v in records),retained=sum(v['chars'][0] for v in records)/sum(v['chars'][1] for v in records),
        large=[v['i'] for v in records if v['over']],changed=sum(t!=s for t,s in zip(targets,S)),code=sha(Path(__file__)),
        status='candidate_only',training=False)
    dump(out/'config.json',cfg)
    print(cfg['stats'],cfg['historical'],cfg['retained'],cfg['large'])
if __name__=='__main__':main(sys.argv[1])
