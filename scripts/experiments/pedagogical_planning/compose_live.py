"""Local, read-only adapter. Only public() output is intended for a planning prompt."""
from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import re
from .release_binding import Binder, LATEST, STATIC, ticket
from .step_writer import Writer, GENERAL
from .binding import fence

MANIFEST='ca60ec9519b6441bbb3e883d16cd654b120942e6273b744f94deaa7d7ab2e24b'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def tag(s):
    # Exact wording after removing direction controls already removed in the planner.
    return hashlib.sha256(re.sub(r'[\u200b-\u200f\ufeff]','',s).encode('utf8')).hexdigest()

@dataclass(frozen=True)
class Request:
    version: str
    receipt: str
    reason: str
    _encoded: str
    def public(self):
        return json.loads(self._encoded)

def fallback(reason):
    return dict(action=None,status=reason,gate=None,body=GENERAL,shown=GENERAL,reference=False,relation=False,route='clarify')

def screened(form,choice,output):
    """Only previously checked, verbatim age reasoning can be exempt. Free text never gets this exemption."""
    s=fence(output,True)
    if s=='keep':return s,False
    template=choice[:2]+'XN'+choice[-1]
    ok=(s=='historical_or_personal' and '过去' in output and fence(output.replace('过去',''),True)=='keep'
        and form.get('age_steps',{}).get(template)==ticket(output))
    return ('keep' if ok else s),ok

class Harness:
    """Use trusted local files. The surrounding application must authenticate the caller."""
    def __init__(self,release):
        home=Path(release).resolve()
        manifest=home/'manifest.json'
        if digest(manifest)!=MANIFEST:raise ValueError('unrecognized release')
        expected=json.loads(manifest.read_text('utf8'))['sha256']
        for name,stamp in expected.items():
            if digest(home/name)!=stamp:raise ValueError('release digest')
        spec=importlib.util.spec_from_file_location('_state_lookup',home/'lookup.py')
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if (module.VERSION,module.ITEM_VERSION)!=(LATEST,STATIC):raise ValueError('wrong schema')
        self._store=module.Store(home)
        self._binder=Binder(self._store,version=LATEST)
        # The package contains fingerprints only. The question text comes from the trusted caller.
        records=json.loads(Path(__file__).with_name('reviewed.json').read_text('utf8'))
        self._forms={k:v for k,v in records.items() if ticket(self._store.get_item(k))==v['item']}
        if len(records)!=len(self._forms):raise ValueError('review mismatch')
        self._writer=Writer(self._store,{z['item'] for z in records.values()},version=LATEST)
        self._error=module.StateError
    def prepare(self,sample_id,q,t,body,*,history=None,arm='own'):
        """Ask the verified release for the frozen key. Optional history triggers full strict replay."""
        try:
            args=sample_id,q,t
            if not all(type(v)==str and v for v in (*args,body)):raise ValueError('input')
            if q not in self._forms or tag(body)!=self._forms[q]['wording']:raise ValueError('item')
            if history is not None:
                self._store.replay(*args,history,task='current_error',version=LATEST)
            o=self._binder.offer(*args,arm)
            facts=self._store.facts(*args,version=LATEST)
            stats={k:{z:v[z] for z in ('n_batches','batch_correct_rate','missing_reason')} for k,v in facts.items()}
            visible=dict(current=re.sub(r'[\u200b-\u200f\ufeff]','',body),text_only=True,
               image_flag=self._forms[q]['image'],statistics=stats,**o.visible())
            return Request(LATEST,ticket([o.tag,visible]),'verified',json.dumps(visible,ensure_ascii=False,allow_nan=False))
        except (self._error,KeyError,TypeError,ValueError,AttributeError,IndexError,OverflowError):
            return Request(LATEST,'','unsupported','{}')
    def respond(self,sample_id,q,t,body,receipt,choice,*,arm='own'):
        """Resolve the same key afresh. Never trust a card, an event id or prose from the model."""
        request=self.prepare(sample_id,q,t,body,arm=arm)
        if not request.receipt or type(receipt)!=str or request.receipt!=receipt:return fallback('unverified')
        args=sample_id,q,t
        o=self._binder.offer(*args,arm)
        link=self._binder.bind(*args,arm,o.tag,choice)
        if link['status']=='invalid':return fallback('invalid')
        text=self._writer.write(*args,choice)
        if text['reason'] not in ('clarification','verified_form'):return fallback('unreviewed')
        check,reviewed_age=screened(self._forms[q],choice,text['text'])
        if check!='keep':
            z=fallback('screened')
            z.update(gate=link['status'],action=choice,body=text['text'],screen=check)
            return z
        fact=link['fact'] if choice[3] in 'PR' and choice[0]!='U' else ''
        bridge=link['bridge'] if choice[0]=='H' else ''
        return dict(action=choice,gate=link['status'],status='ready',body=text['text'],shown=fact+bridge+text['text'],
            reference=bool(fact),relation=bool(bridge),route=text['reason'],screen=check,verified_age=reviewed_age)
