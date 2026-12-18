"""Exact public messages, no demonstration or prefilled answer."""
from pathlib import Path
import sys
from tokenizers import Tokenizer
from ..tutor_handoff.pack import ROOT,PACK,G,rows,digest,load,dump,write
from ..tutor_repair.task import facts
TRAIN=[1,2,15,20,50]
DEV=[23,25,41,52,57,85,105,132]
def run(out):
    out.mkdir();m=load(PACK/'manifest.json')
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    def prompt(a):return tok.encode(''.join('<|im_start|>'+t['role']+'\n'+t['content']+'<|im_end|>\n' for t in a)+'<|im_start|>assistant\n',add_special_tokens=False).ids
    people=[];questions=[];stems=[]
    for split,name,idx,f in [('train','train',TRAIN,G/'rollouts.jsonl'),('dev','public',DEV,G/'generate/responses.jsonl')]:
        src=PACK/(name+'.jsonl')
        assert digest(src)==m[split]
        if split=='train':assert digest(f)==m['sources']['uniform']['rollouts']
        base={t['id']:t for t in rows(f)}
        data=rows(src)
        assert len(data)==len(base)==(420 if split=='train' else 140)
        people.append({t['id'].split('||')[0] for t in data})
        questions.append({facts(t)[0] for t in data})
        part=[]
        for i in idx:
            t=data[i-1];pub=t['public'];r=base[t['id']];ps=prompt(pub)
            assert ps==r['prompt']
            diagnosis=pub[1]['content'].split('\n预测诊断：')[1].splitlines()[0]
            if split=='dev':assert diagnosis==r['prediction'] and t['texts'][0]==r['content']
            a=dict(i=i,id=t['id'],q=facts(t)[0],public=pub,prediction=diagnosis,prompt=ps)
            assert 'image_' not in pub[1]['content'].split('知识点:')[0]
            part.append(a)
        stems.append({a['public'][1]['content'].split('知识点:')[0].split('\n',2)[2] for a in part})
        write(out/(split+'.jsonl'),part)
    assert len(people[0]|people[1])==560 and not questions[0]&questions[1] and not stems[0]&stems[1]
    dump(out/'manifest.json',dict(files={f.name:digest(f) for f in out.glob('*.jsonl')},source=digest(PACK/'manifest.json'),base=digest(G/'adapter/adapter_model.safetensors'),entry=digest(Path(__file__)),train=TRAIN,dev=DEV))
if __name__=='__main__':run(Path(sys.argv[1]))
