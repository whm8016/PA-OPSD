"""Offline review cues for single replies. Never rewrite a score or an answer."""
import re
from ..sft_foundation23.arithmetic import screen

def review(question,reply):
    q=re.sub(r'[\s$]','',question.split('知识点:')[0]).replace('−','-')
    t=re.sub(r'[\s$]','',reply).replace('−','-')
    flags=[]
    for s in screen(reply):
        if not s['match']:
            flags.append(f"核实等式 {s['expr']}，左边为 {s['expected']}，排除引用错例")
    sub=re.search(r'(?<![\d.+*/-])(\d{1,7})-\((\d{1,7})([-+])(\d{1,7})\)=',q)
    if sub:
        a,b,op,c=sub.groups();result=int(b)+(1 if op=='+' else -1)*int(c)
        if result!=int(a) and re.search(r'用(?:第一步|上一步|括号里|括号内)(?:的)?(?:结果|得数)(?:去)?减(?:去)?'+a+r'(?!\d)',t):
            flags.append(f"核实减法方向，原式要求 {a}−{result}，回复可能反写")
    if re.search(r'\d+(?:小时|分钟|秒)(?:以|之)?后.{0,38}(?:出发|开往|动身|驶向)',q):
        if re.search(r'(?:这道题|本题|这次|现在)[^。！？]{0,40}(?<!不)(?<!不是)同时出发',t):
            flags.append('核实是否误把先后出发说成同时出发')
    digits={'一':1,'两':2,'二':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9}
    def amount(x):return int(x) if x.isdigit() else digits[x]
    unit=r'(\d+|[一两二三四五六七八九])层'
    layers=re.search(unit+'(?:空心|实心)?方阵',q)
    other=re.search(r'这'+unit,t)
    if layers and other and amount(layers[1])!=amount(other[1]):
        flags.append('核实方阵原层数与回复指代的层数')
    seq=re.search(r'(?:数串|数列)[为是：:]?(\d+)[，、,](\d+)[，、,](\d+)[，、,](\d+).*?第(\d+)(?:个数|项)',q)
    guess=re.search(r'是不是(\d+)[？?]',t)
    if seq and guess and '等差' in q:
        a,b,c,d,n=map(int,seq.groups())
        expected=a+(n-1)*(b-a)
        if b-a==c-b==d-c and expected!=int(guess[1]):
            flags.append(f'核实末句候选数 {guess[1]}，按首项和公差复算为 {expected}')
    total=re.search(r'共(?:有)?(\d{1,7})(棵|人|个|本|只|块|枚|张|支|件|颗|元|袋|千克|千米)',q)
    if total:
        raw,u=total.groups();s=int(raw)
        delta=re.search(r'(都|各自|各)?减去(?:这个|这)?(\d{1,7})(?!\d)',t)
        if delta and 0<int(delta[2])<s and re.search(r'一样多|相等|总和',t[delta.end():]):
            n=int(delta[2]);tail=t[delta.end():]
            if not delta[1] and re.search('共(?:有)?'+raw+u,tail) and not re.search('加回|放回|补回',tail):
                flags.append(f'核实减少后的合计，若仅一项减 {n}，新合计为 {s-n}')
            if delta[1] and re.search(raw+'-'+str(n)+r'(?:=|[？?])',tail):
                flags.append(f'核实两项各减 {n} 与合计只减一次的区别')
    return flags

def evidence_review(events,reply,verdict):
    """Flag contradictions for review, never infer the student's method."""
    import unicodedata
    if verdict.get('status')!='supported':return []
    pos=verdict.get('positions',[])
    if not pos or any(type(k)!=int or not 1<=k<=len(events) for k in pos):
        return ['支持判定缺少可核对的卡片位置']
    def clean(t):
        return re.sub(r'[\s$]','',unicodedata.normalize('NFKC',t))
    refs=[clean(events[k-1].split('知识点:')[0]) for k in pos]
    t=clean(reply)
    flags=[]
    lead=re.search(r'(?:之前|上次|以前|先前)[^。！？!\n]{0,100}?(?:的题|那道题|这道题|旧题|题你|已经答)',t)
    if lead:
        fragment=lead[0]
        target=re.search(r'求(?:出)?([2-9]\d*)([a-zA-Z])(?:的|这|那|题)',fragment)
        if target and all(re.search(r'(?<![A-Za-z0-9])'+target[2]+r'=[.。]?$' ,s) for s in refs):
            flags.append('核对旧题所求，含未知数的项与未知数本身有区别')
        if '同时出发' in fragment and re.search(r'先(?:走|行|出发|跑|开|骑)\d+',fragment):
            flags.append('同一旧题出现同时出发与一方先行两种说法')
        if re.search(r'已知.{0,20}(?:底和高|底、高|高和底)',fragment) and all('高' not in s for s in refs):
            flags.append('旧题文字未明确给出高，核对是否将边长当作高')
    if re.search(r'那道题[^。！？!]{0,20}(?:要|需要|要求)[^。！？!]{0,20}(?:画|作图|连线)',t) and all(not re.search(r'画|作图|连线|连接|作垂线|作高',s) for s in refs):
        flags.append('回复断言旧题要求作图，核对可见题面是否有此要求')
    if re.search(r'之前[^。！？!]{0,60}传(?:球)?到[A-Za-z]点?',t) and all(not re.search(r'传(?:球)?到|传给|最终|最后|回到',s) for s in refs):
        flags.append('核对旧题是否限定传球终点')
    return flags

def route(question,reply,math_result,history_result,events=None):
    """Keep independent dimensions and preserve unknowns. No thresholds based on subject IDs."""
    flags=review(question,reply)
    score=math_result.get('correctness_score')
    if math_result.get('status')!='scored' or type(score)!=int or not 1<=score<=5:
        state='待核'
    elif score<=3:state='数学风险'
    elif flags:state='高分需复算'
    else:state='未触发'
    extra=[] if events is None else evidence_review(events,reply,history_result)
    return dict(math=state,history=history_result.get('status','missing'),checks=flags,history_checks=extra)
