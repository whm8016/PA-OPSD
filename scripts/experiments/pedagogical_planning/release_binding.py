"""Deployment adapter for the read-only lane-1 store, without access to evaluation data.

The caller supplies an authenticated sample key, current question and cutoff. Only the
projection from offer() can enter a model prompt. Decision receipts stay on the server.
"""
import hashlib,json
from dataclasses import dataclass
from functools import lru_cache

CHANNEL='same_condition_role'
LABEL='lt-state-20261218.1'
LATEST='lt-state-20261218.2'
STATIC='lt-static-20261218.2'
# Pair-specific wording after checking both printed problems. Unknown pairs remain unavailable.
PAIR={
    ('2287','1118'):'两题都给出了被除数、商和余数，要找的是除数。',
    ('2999','2821'):'两题都把过去、现在和将来的年龄联系起来，要找较小者现在的年龄。',
    ('1035','1140'):'两题都给了差和倍数，要找较大的量。',
    ('2431','2424'):'两题都求被除数。注意这道题给的总和还包括商和余数。',
    ('2288','2424'):'两题都给了被除数与除数的和，以及商和余数，要求被除数。',
}
for q,r in [('2426','1122'),('1122','2285'),('3581','1122'),('1122','2290')]:
    PAIR[q,r]='两题都给了除数、商和余数，要找被除数。'
for r in ['2678','2286']:
    PAIR['2291',r]='两题都在给定除数和商、余数不为零时求最大的被除数。'

def ticket(record):
    msg=json.dumps(record,ensure_ascii=False,separators=(',',':'),sort_keys=True)
    return hashlib.sha256(msg.encode()).hexdigest()
@dataclass(frozen=True)
class Entry:
    i:int
    pos:int
    q:str
    time:str
    correct:int
    bridge:str
@dataclass(frozen=True)
class Offer:
    tag:str
    options:str
    cards:tuple
    matched:int
    support_batches:int
    identity:tuple
    arm:str
    def visible(self):
        return dict(cards=[dict(code=k,relation=e.bridge,outcome='对' if e.correct else '错') for k,e in self.cards],
            available=bool(self.cards),support_batches=self.support_batches if self.arm!='none' else None,
            choices=['AHU','OCL',self.options+'X','PRBN','SFW'])
class Binder:
    def __init__(self,store,version=LABEL):
        if version not in (LABEL,LATEST):raise ValueError('unknown state schema')
        self._store=store
        self._version=version
    @lru_cache(maxsize=512)
    def _find(self,sid,q,t):
        state=self._store.get_state(sid,q,t,task='current_error',version=self._version)
        if state['version']!=self._version:raise ValueError('state schema')
        current=self._store.get_item(q)
        if current['version']!=STATIC or state['item_version']!=STATIC:raise ValueError('version')
        ch=state['channels'][CHANNEL];candidates=[]
        conflict={x['question_id'] for x in state['opposing_retries']}
        for expected,role in enumerate(['counter_i','support_i']):
            if not ch[role]:continue
            group=[]
            for i in ch[role]:
                e=self._store.resolve(sid,q,t,i,CHANNEL)
                old=self._store.get_item(e['q'])
                if old['version']!=STATIC or e['t']>=state['cutoff'] or not e['first'] or e['i']!=i:
                    raise ValueError('event does not meet the contract')
                if type(e['correct'])!=int or e['correct']!=expected or old['cluster']==current['cluster']:
                    raise ValueError('identity or outcome mismatch')
                a,b=current['math'],old['math']
                if not a or not b or not a['goal_key'] or any(a[k]!=b[k] for k in ('op','condition','goal_key')):
                    raise ValueError('unsupported relationship')
                if e['q'] in conflict or (q,e['q']) not in PAIR:continue
                group.append(Entry(i,e['pos'],e['q'],e['t'],expected,PAIR[q,e['q']]))
            if group:candidates.append(max(group,key=lambda e:(e.time,-e.i)))
        # Sort independently of success. No event ID, time or position is visible to the model.
        candidates.sort(key=lambda e:ticket(['1218',sid,e.i]))
        return tuple(candidates),ch['n_events'],ch['n_batches'],state['cutoff']
    def offer(self,sid,q,t,arm='own'):
        if arm not in ('own','alias','reverse','none'):raise ValueError('arm')
        cards,n,batches,cutoff=self._find(sid,q,t)
        if arm=='reverse':cards=cards[::-1]
        if arm=='none':cards=()
        symbols='JM' if arm=='alias' else 'KV'
        exposed=tuple(zip(symbols,cards))
        identity=(sid,q,cutoff,'current_error',self._version,STATIC)
        tag=ticket([identity,arm,symbols,n,batches,[(k,vars(e)) for k,e in exposed]])
        return Offer(tag,symbols,exposed,n,batches,identity,arm)
    def bind(self,sid,q,t,arm,receipt,choice):
        offer=self.offer(sid,q,t,arm)
        if type(receipt)!=str or offer.tag!=receipt:raise ValueError('wrong request')
        def blank(reason):
            return dict(status=reason,fact='',bridge='',i=None)
        if type(choice)!=str or len(choice)!=5 or any(z not in opt for z,opt in zip(choice,offer.visible()['choices'])):
            return blank('invalid')
        code=choice[2];use=choice[3]
        if code=='X' and use=='N':return blank('declined')
        if code=='X' or use=='N':return blank('inconsistent')
        ev=dict(offer.cards).get(code)
        if ev is None:return blank('unavailable')
        if (use=='P' and ev.correct!=1) or (use=='R' and ev.correct!=0):return blank('conflict')
        fact=ev.time.replace('T',' ')+f"，你在题[{ev.q}]的这次作答中答"+('对' if ev.correct else '错')+'了。'
        return dict(status='accepted',fact=fact,bridge=ev.bridge,i=ev.i)
