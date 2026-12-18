"""Prepare independently pinned correction spans. No full-response labels."""
from pathlib import Path
import sys, shutil
from tokenizers import Tokenizer
from ...tutor_repair.task import digest as sha, write as save, add, rows, facts, read
BASE=Path('outputs/pa_opsd/pivot_math_20261217_r1')
GATE=BASE.parent/'evidence_gate_20261216_r1'
OLD=BASE.parent/'tutor_replay_20261216_r1/input01'
SPECS=[
  {
    "0": "10>11",
    "1": "4>2",
    "2": "24>14",
    "6": "减>加",
    "7": "6>3",
    "8": "+>-",
    "9": "7>6",
    "10": "21>24",
    "11": "−>+",
    "12": "+>-",
    "13": "5>6",
    "16": "+>-",
    "17": "两>三",
    "19": "2>3",
    "20": "9>8",
    "21": "+>-",
    "22": "3>4",
    "23": "4>6",
    "24": "4>2",
    "26": "+>-",
    "28": "乘>除",
    "29": "30>31",
    "30": "7>6",
    "31": "3>2",
    "32": "大>小",
    "33": "10>15",
    "34": "80>81",
    "37": "8>5",
    "38": "7>8",
    "39": "750>650",
    "41": "4>3",
    "42": "+>-"
  },
  {
    "0": "−>+",
    "2": "多2>多1",
    "3": "22>21",
    "4": "+>-",
    "6": "+>-",
    "10": "4>3",
    "11": "5>6",
    "12": "偶>奇",
    "14": "三>两",
    "15": "的2>的4",
    "16": "−>+",
    "17": "以9>以8",
    "18": "2>3",
    "20": "+>-",
    "21": "+>-",
    "22": "->+",
    "23": "的1>的2",
    "24": "3>2",
    "25": "的2>的3",
    "28": "1>0",
    "30": "6>8",
    "31": "成9>成8",
    "32": "的9>的8",
    "34": "->+",
    "36": "一>两",
    "37": "−>+"
  }
]
PINS=['26d6d42cef4000d3f68a2c682513184d9746c61d5b0b4eba05027eca22bea78f',
      '97dea491a9f267ce633c4bec7e0e3eb1897f3d901b55a124780761350a346068']
def run(out):
    out.mkdir()
    t=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    src=GATE/'full_panel01/dev.jsonl'
    assert sha(src)=='7e3685cf1a0ad8e0ca123d4fa129cd8e3da205651ed08ddfbb0099775be560ef'
    shutil.copyfile(src,out/'dev.jsonl')
    dev=rows(src)
    orig={x['id']:x['uniform']['text'] for x in rows(GATE/'audit_full01/paired.jsonl')}
    for stage,ds,spec,pin in zip(['train','probe'],['train','dev'],SPECS,PINS,strict=True):
        path=OLD/(ds+'.jsonl')
        assert sha(path)==pin
        data=rows(path)
        for j,x in enumerate(data):
            assert x['split']==ds and facts(x)[0]==x['q']
            if ds=='dev':
                y,=[z for z in dev if z['id']==x['id']]
                assert y['prompt']==x['prompt'] and y['public']==x['public'] and orig[x['id']]==x['original']
            if str(j) not in spec:continue
            left,right=spec[str(j)].split('>')
            context=t.decode(x['prefix'])
            edit=t.decode(x['edits'][1])
            fake=edit.replace(left,right,1)
            a=x['prefix']+x['edits'][1]
            b=t.encode(context+fake).ids
            full=x['texts'][1]
            assert full.startswith(context+edit) and x['original'].startswith(context)
            tail=full[len(context+edit):]
            pos,=[i for i,(g,h) in enumerate(zip(a,b,strict=True)) if g!=h]
            assert pos>=len(x['prefix']) and t.encode(context+edit).ids==a
            assert t.encode(full).ids[:len(a)]==a and t.encode(context+fake+tail).ids[:len(b)]==b
            assert t.encode(full).ids[len(a):]==t.encode(context+fake+tail).ids[len(b):]
            add(out/(stage+'.jsonl'),dict(index=j,id=x['id'],q=x['q'],public=x['public'],prompt=x['prompt'],
                context=x['prefix'],tokens=x['edits'][1],positive=context+edit,negative=context+fake,
                pivot=pos-len(x['prefix']),bad=b[pos]))
    train,probe=[rows(out/(k+'.jsonl')) for k in ('train','probe')]
    assert len({x['id'].split('||')[0] for x in train+dev})==172
    assert not {x['q'] for x in train}&{x['q'] for x in dev}
    assert (len(train),len(probe),len(dev))==(32,26,140)
    save(out/'manifest.json',dict(seed=1216,lr=1e-5,arms=['vocab','binary'],sources=PINS,
          plan=sha(BASE/'预案.md'),code=sha(__file__),files={f.name:sha(f) for f in out.glob('*.jsonl')}))
    print(len(train),len(probe),len(dev))
if __name__=='__main__':run(BASE/sys.argv[1])
