"""Use the same hidden launch and audited probe with a separate immutable word-pair packet."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import datetime, os, re, subprocess, sys
from . import R, read, rows, dump, sha, hidden
from . import recover, resume, line, two_batch, modal_batch, word_pair as words

@contextmanager
def controls():
    # modal_batch already checks all paired logits on the short batch. Reuse its
    # packet validation and guard scopes without modifying the modal experiment.
    with recover.patch_all(),patch.object(modal_batch,'modal',words),modal_batch.bindings():
        base=line.inspect_transport
        def registered():
            saved=base()
            for f in (Path(__file__), Path(words.math_word.__file__), *words.PREVIOUS):
                saved[str(f)]=sha(f)
            return saved
        with patch.object(line,'inspect_transport',registered):
            assert line.UUID==recover.GPU
            yield


def dry(tag):
    assert re.fullmatch('wordpack[0-9]{2}',tag)
    lock=words.prepare()
    root=R/tag
    root.mkdir()
    with controls():
        jobs=[root/v for v in words.NAMES]
        packets=[two_batch.bind(j,line.UUID) for j in jobs]
        assert not any((j/'launched.json').exists() for j in jobs)
        x,y=[rows(j/'payload/probe.jsonl') for j in jobs]
        assert [p['smoke'] for p in packets]==[True,False]
        assert all(p['conditions']==list(words.GROUPS) for p in packets)
        assert x==y[:4] and len(x)==4 and len(y)==128
        assert packets[1]['sha']['probe.jsonl']==lock['probe']
        dump(root/'verified.json',dict(transport=line.inspect_transport(),data=sha(words.HERE/'locked.json'),
            gpu=0,training=0,api=0,paired=93,n=128,dev=0,payload=[sha(j/'payload/bind.json') for j in jobs]))
        print('Verified input packets',tag)


def dispatch(action,tag,*args):
    hidden()
    assert re.fullmatch('line[0-9]{2}', tag) and int(tag[-2:])>=76
    assert (action=='check' and not args) or (action=='runs' and args==words.NAMES)
    words.prepare()
    with controls():
        cert=read(R/'wordpack01/verified.json')
        assert cert['transport']==line.inspect_transport() and cert['data']==sha(words.HERE/'locked.json')
        if action=='runs':
            for k in ('recall_fit03','relation_fit03','depth_fit03','probe_fit03'):
                assert recover.returns.one(R/k)['exit']==0
        line.main(action,tag,*args)


def start(args):
    assert os.name=='nt' and args[0] in ('check','runs')
    stem=datetime.datetime.now().astimezone().strftime('%H%M%S_%f')+'_word_batch'
    path=R/(stem+'.log')
    with path.open('xb') as f:
        launch=[sys.executable,'-B','-X','utf8','-u','-m',__package__+'.word_batch','dispatch',*args]
        p=subprocess.Popen(launch,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,env={**os.environ,'PYTHONHASHSEED':'0','PYTHONUTF8':'1'})
    dump(R/(stem+'.start.json'),dict(module='word_batch',argv=args,pid=p.pid,log=str(path),expected=recover.GPU))
    print(p.pid,path)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Require assertions')
    verb,*args=sys.argv[1:]
    if verb=='start':start(args)
    elif verb=='dispatch':dispatch(*args)
    elif verb=='dry':dry(*args)
    else:raise ValueError(verb)
