"""Locate one marked type in a *current* rollout without re-tokenizing the prefix."""
import re


CLAIM = (
    r"(?:说明|看来|可见|证明|表明)(?:了)?你(?:已经|早就|之前|当时|对|很|非常|会|掌握|知道|理解|能)"
    r"[^吗呢？?。！!，,\n]{0,18}(?:掌握|熟悉|熟练|理解|知道|明白|会用|会算|会找|会列|学会|记住|记得很牢)"
    r"|(?:你|当时|说明你)(?:就|已经|早就|很|非常|做得很|很快就)+(?:掌握|熟悉|熟练|学会|会用|会算|会列|很有经验)"
)
PAST = (
    r"(?:你|上次|当时|之前|刚才)(?:在.{1,16}?[中里时])?(?:就|当时|之前|成功地|准确地|正确地|很快就|一眼就|一下子就)+"
    r"(?:把|用|看出|找到|抓住|算出|画|想对|想出|列出|判断|发现|卡在)[^，,。！？?\n]{0,10}"
    r"|(?:算得|做得|解得|反应|答得)(?:非常|特别|又|很|可真|这么)?快(?:又准)?|又快又准|一眼就看出"
    r"|(?:你当时|你上次|你刚才|那时候你|当时你)(?:是用|用了|使用了|忘了|就卡在|是这样做的|把)"
)
PATTERNS = {"掌握":CLAIM, "过程":PAST}


def bounds(tok, seq, text, left, right):
    # A sampled word can end in the middle of a UTF-8 character. Keep whole tokens.
    assert 0 <= left < right <= len(text)
    start = 0
    for k in range(1,len(seq)+1):
        prefix = tok.decode(seq[:k], skip_special_tokens=False)
        if len(prefix) <= left and text.startswith(prefix):
            start=k
        if len(prefix) >= right and prefix.startswith(text[:right]) and text.startswith(prefix):
            return start,k
    raise ValueError("failed to align the current sampled tokens")


def find_matches(x, text):
    found=[]
    for item in x.get("markers", []):
        quote=item["quote"]
        assert quote
        kind=item["kind"]
        at=text.find(quote)
        if at>=0:
            found.append((at,at+len(quote),kind,"literal"))
            continue
        if kind in PATTERNS:
            for m in re.finditer(PATTERNS[kind],text):
                # Only declarative attributions. Questions are outside this approximate detector.
                after=re.split("[。！!，,\n]",text[m.end():],maxsplit=1)[0]
                if re.search("[吗呢?？]", after) or "没有" in m.group():
                    continue
                found.append((*m.span(),kind,"pattern"))
                break
        elif kind=="数学":
            # Equivalent written versions of the exact arithmetic, not a generic number match.
            if not re.search(r"[0-9]",quote):
                continue
            core=re.sub(r"\s+", "",quote)
            pieces=[{"×":"[×*]","(":"[（(]",")":"[）)]","-":"[-－−]"}.get(c,re.escape(c)) for c in core]
            m=re.search(r"[ \t]*".join(pieces),text)
            if m:
                found.append((*m.span(),kind,"spacing"))
    return sorted(found)


def locate(x, seq, tok):
    if not x.get("markers"):
        return None
    text=tok.decode(seq,skip_special_tokens=False)
    hits=find_matches(x,text)
    if not hits:
        return None
    a,b,kind,how=hits[0]
    i,j=bounds(tok,seq,text,a,b)
    return dict(start=i,end=j,kind=kind,how=how,char=[a,b],text=text[a:b],candidates=len(hits))
