"""Extract strict-past question stems and compute local CPU BGE vectors."""
from pathlib import Path
import re, sys, traceback, json
import numpy as np
from ..clean420.verify import DATA
from ..clean420 import source, rows, lines, dump, textsha, sha, PIN
from ..diagnoser_evidence.evidence import fields
from .download import MODEL, REV, CHECK

BASE = Path('outputs/pa_opsd/history_retrieval420_20261222_r1')
H = DATA / 'history_features_lastq.jsonl'


def public():
    panel = [(r['id'], json.loads(r['public'][1]['content'].split('学情记录\n')[1].splitlines()[0])['可引用历史'])
             for r in source()]
    all_ids = {k for k, _ in panel}
    found = {}
    for r in rows(H):
        now = r['question_info']
        k = str(r['uid']) + '||' + textsha(now)
        if k in all_ids:
            assert k not in found
            found[k] = now, r['history_info']
    assert len(panel) == len(all_ids) == len(found) == 420
    assert len({k.split('||')[0] for k in found}) == 420
    for i, (k, old) in enumerate(panel, 1):
        now, history = found[k]
        assert len(history) == 199
        yield i, k, now, history, old


def stem(text):
    raw = text.split('\n知识点:')[0].split('\n', 1)[1].split('\nA:')[0]
    raw = raw.replace('$', '')
    raw = re.sub(r'question_\d+-image_\d+|^(单选|填空):', '', raw)
    return re.sub(r'\s+', '', raw).strip() or '图示'


def eligible(now, history):
    now_time = fields(now)['date']
    for pos, t in enumerate(history, 1):
        p = fields(t)
        gap = int((now_time - p['date']).total_seconds())
        assert gap >= 0
        if gap > 0 and p['result'] in ('正确', '错误'):
            yield pos, t, p, gap


def embed(out):
    assert sha(MODEL / 'model.safetensors') == CHECK
    import torch, transformers
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(6)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(MODEL, use_safetensors=True, local_files_only=True, trust_remote_code=False).cpu().eval()
    cases = list(public())
    lines(out/'manifest.jsonl', [dict(i=i, id=k) for i,k,*_ in cases])
    stems = sorted({stem(t) for _,_,q,h,_ in cases for t in [q, *(t for _,t,_,_ in eligible(q,h))]}, key=lambda x:(len(x), x))
    assert all(not re.search(r'\[\d+\]|时间:|结果:|知识点:|question_\d+-image_', x) for x in stems)
    lines(out/'stems.jsonl', stems)
    config = dict(model=MODEL.as_posix(), commit=REV, model_files={p.name: sha(p) for p in MODEL.iterdir() if p.is_file()},
                  torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__,
                  batch_size=64, src=PIN, history=sha(H), script=sha(Path(__file__)), n=len(stems), device='cpu')
    dump(out/'config.json',config)
    vecs = []
    largest = 0
    with torch.inference_mode():
        for i in range(0,len(stems),64):
            batch = tok(stems[i:i+64], padding=True, truncation=False, return_tensors='pt')
            largest = max(largest, batch['input_ids'].shape[1])
            assert largest <= 512
            v = model(**batch).last_hidden_state[:,0]
            vecs.extend(torch.nn.functional.normalize(v, dim=-1).numpy())
            if not i%640: print(i, len(stems), largest, flush=True)
    x = np.array(vecs)
    assert len(x) == len(stems) and np.isfinite(x).all() and np.allclose(np.linalg.norm(x,axis=1),1)
    np.save(out/'vectors.npy',x)
    return dict(shape=list(x.shape), max_tokens=largest, truncated=0, sha=sha(out/'vectors.npy'), stems=sha(out/'stems.jsonl'))


def run(fn):
    if not __debug__ or not re.fullmatch(r'[a-z_]+\d+',sys.argv[1]):
        raise ValueError('run id and assertions required')
    out = BASE / sys.argv[1]
    out.mkdir(exist_ok=False)
    try:
        with (out/'log.txt').open('x',encoding='utf8') as log:
            import contextlib
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                info = fn(out)
        dump(out/'status.json',dict(ok=True, **info))
    except BaseException:
        dump(out/'status.json',dict(ok=False,error=traceback.format_exc()))
        raise


if __name__ == '__main__':
    run(embed)
