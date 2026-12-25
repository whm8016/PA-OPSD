"""Provide verifiable environment feedback before relying on fallible free-form critique."""
import re,json
from contextvars import ContextVar
if __package__:
    from . import review as short
else:
    import compact as short
base=short.base
current=ContextVar('current')
prefix=re.compile(r'\[(\d+)\]|【(\d+)】|(?:编号|第)\s*(\d{3,8})(?:题|号|[）)])')
def environment(row,parts):
    public=row['public'][-1]['content']
    now,body=public.split('学情记录\n',1)
    qid=now.splitlines()[1][1:-1]
    record=json.loads(body.split('\n预测诊断',1)[0])
    allowed={}
    for h in record['可引用历史']:
        allowed.setdefault(h.splitlines()[0][1:-1],set()).add(h.split('结果: ')[-1].strip())
    hits=[]
    for p in parts:
        text=p['text']
        def emit(quote,advice,source):
            hits.append(dict(n=p['n'],end=p['end'],quote=quote,advice=advice,source=source))
        for m in prefix.finditer(text):
            key=next(v for v in m.groups() if v is not None)
            if key==qid:continue
            if key not in allowed:
                emit(m.group(),'学情卡没有这道题的记录。撤回关于它和学生表现的断言，改用当前题的已知条件。','outside')
            elif allowed[key]=={'错误'} and (re.search('做对(?:了|过)?的(?:那道题?)?\\s*$',text[:m.start()]) or re.match('(?:题)?(?:里|中)?(?:表现得|做得|做|答)(?:很棒|非常棒|对)',text[m.end():])):
                emit(m.group(),'学情卡只记了这道题答错。不能说做对，也不能推断当时用了哪种解法。','reversed')
        if ('减数' in now and '漏' in now and '个位' in now and '0' in now):
            m=re.search(r'(?:少了?|减少了?)\s*(?:10|十)(?![0-9倍])',text)
            if m:
                emit(m.group(),'去掉末尾的零要按十倍关系核对。先问原来的减数是现在的几倍，不能把它当成固定减十。','factor')
        if '被减数' in now and ('末尾' in now or '末位' in now) and '0' in now:
            m=re.search(r'差(?:也|就|会|同样|应该|变成|变为|扩大|跟着|随之|是|原来|的|了|放大|要){1,12}(?:10|十)倍',text)
            if m and not re.search('不|吗|？',text):
                emit(m.group(),'只有被减数扩大，减数不变。要比较差增加多少，不能把原来的差整体乘十。','difference')
    return hits

def parse(text,parts,truncated=False):
    hits=environment(current.get(),parts)
    if hits:
        # First verifiable violation only. Keep all later text for the student's new suffix.
        return 'valid',hits[:1]
    reason,notes=short.parse(text,parts,truncated)
    if not notes:return reason,[]
    x=notes[0]
    if 'image_' in current.get()['public'][-1]['content'].split('学情记录')[0]:
        return 'unseen_image',[]
    if x['quote'] not in parts[x['n']-1]['text']:return 'nonunique',[]
    x['source']='self'
    return reason,notes

def install():
    init=base.prepare
    if getattr(init,'grounded',False):return
    def prepare(tok,row,draft,review,stops,method):
        ctx=current.set(row)
        try:return init(tok,row,draft,review,stops,method)
        finally:current.reset(ctx)
    prepare.grounded=True
    short.install()
    base.parse=parse
    base.prepare=prepare
if not __package__:
    install()
    from base_live import *
