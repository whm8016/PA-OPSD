"""Conservative first supported intervention. Replayable with the CPU tokenizer."""
import json
import re

GENERIC = "请复核学情事实和数学关系，并重新写出准确的引导。"
RESULT = re.compile(r"(?:答|做|算)([对错])(?:过|了|的|啦|[！。，])")
UNSUPPORTED = re.compile(
    r"又快又对|做得很快|很快就(?:答|做|算)|已经(?:完全)?掌握|已经很熟悉|肯定(?:掌握|会)|"
    r"(?:当时|那次|那时候)你(?:用的是|是先|先算|用了|算出了|把.{1,20}写反了)"
)
HISTORY = re.compile(r"之前|上次|以前|那次|那道|当时|做对过|答对过|做错过|答错过")
NUM = re.compile(r"\d+(?:\.\d+)?")
EVIDENCE = re.compile(r"学情依据：\[(\d+)\] 当次(正确|错误)。题意为“([^”]+)”。")
SENTENCE = re.compile(r"^[^。！？\n]{1,100}[。！？\n]")
IDENTIFIER = re.compile(r"\[(\d+)\]|第(\d+)题|题(?:目)?[（(](\d+)[）)]")

def quantities(clause, events):
    """Keep ordinary numerical parentheses, exclude explicit identifiers of visible records."""
    known = {key for key, _, _ in events}
    def omit(match):
        key = next(value for value in match.groups() if value is not None)
        return " " if key in known else match[0]
    return set(NUM.findall(IDENTIFIER.sub(omit, clause)))

def private(messages, note):
    return [messages[0],dict(role="user",content=messages[1]["content"]+"\n"+note)]

def history(row):
    raw = row["public"][1]["content"].split("学情记录\n")[1].splitlines()[0]
    records = json.loads(raw)["可引用历史"]
    return [(h.splitlines()[0][1:-1], h.split("\n",1)[1].split("\n知识点:")[0].replace("$",""),
             h.rsplit("结果: ",1)[-1]) for h in records]

def wrong_result(clause, events):
    claims = list(RESULT.finditer(clause))
    if len(claims) != 1 or re.search(r"没|是否|不一定|是不是|吗|如果|[？?]",clause):
        return None
    numbers = quantities(clause, events)
    matches = []
    for key, title, result in events:
        if len(numbers)>=2 and numbers <= set(NUM.findall(title)):
            matches.append((key,result))
        elif re.search(r"被减数.{0,6}多写.{0,4}[0零]",clause) and re.search(r"被减数.{0,6}多写.{0,4}[0零]",title):
            matches.append((key,result))
        elif re.search(r"底角.{0,3}(30|80)",clause) and re.search(r"底角.{0,3}(30|80)",title) and numbers & set(NUM.findall(title)):
            matches.append((key,result))
        elif "["+key+"]" in clause:
            matches.append((key,result))
    if len(matches) != 1:
        return None
    key, truth = matches[0]
    if truth == ("正确" if claims[0][1]=="对" else "错误"):
        return None
    return f"请核对旧题[{key}]，这条记录的作答结果是{truth}。只陈述能核对的事实。"

def detect(text, events):
    """Only completed clauses. Lack of evidence is never labeled a contrary fact."""
    first = SENTENCE.match(text)
    if not first:
        return None
    clause = re.split(r"这次|现在|这道新题|今天|这回",first[0])[0]
    if not HISTORY.search(clause):
        return None
    issue = wrong_result(clause,events)
    if issue:
        return "result",issue
    follow = SENTENCE.match(text[first.end():])
    if (UNSUPPORTED.search(first[0]) and not re.search("[？?吗]", first[0])) or (
        follow and not re.search("[？?吗]",follow[0]) and
        re.match(r"(?:那时候|当时|那次)你(?:是先|用了|算出了|把.{1,20}写反了)",follow[0])
    ):
        return "process","记录没有提供解法、用时和掌握程度。请只陈述可查的题意和当次结果。"
    values = quantities(clause, events)
    if len(values)>=2 and not re.search(r"[？?吗]|例如|比如|假设|如果",clause):
        if not any(values <= set(NUM.findall(body)) for _,body,_ in events):
            return "numbers","可引用题面里找不到同时写出这些数字的记录。省去未核实的旧题数字，重新核对题意。"
    missing = set(re.findall(r"\[(\d+)\]|第(\d+)题",clause))
    if any((a or b) not in {k for k,_,_ in events} for a,b in missing):
        return "reference","该题号在可引用历史中找不到，请依据卡内题意回顾，省去内部编号。"
    return None

def math_issue(row,text):
    # Require an explicit, complete contradiction with the verified hint.
    patterns = {
        "[3817]":r"100[”」]?[，,]?漏掉(?:一个)?0后就变成了[“「]?1(?!\d)|减数(?:变小|减少)[了，,]*差(?:就|会|也)*变小",
        "[1125]":r"余数(?:也|仍然|还是|保持|仍|都)*不变|商(?:也|会|跟着)*扩大(?:了)?10倍",
        "[2673]":r"周长(?:会|也|就)?(?:变小|变大|增加|减少)|四条边的长度(?:也|就)?改变了",
        "[2291]":r"最大(?:的)?余数(?:是|为|等于)17(?!\d)|余数最大(?:是|为)17(?!\d)",
        "[2288]":r"被除数\s*[=＝]\s*除数\s*[×*]\s*49\s*[-−]\s*19",
    }
    pattern = patterns.get(row["public"][1]["content"].splitlines()[1])
    if not pattern:
        return None
    for sentence in re.finditer(r"[^。！？\n]+[。！\n]",text):
        part=sentence[0]
        if re.search(r"之前|上次|那道|不是|如果|是否|假如|吗|不能|[?？]",part):
            continue
        if re.search(pattern,part):
            return sentence
    return None

def plan(row, draft, decode, arm):
    text = decode(draft)
    check = detect(text,history(row))
    evidence = EVIDENCE.search(row["teacher"][1]["content"].split("教师备课（不照抄）\n")[1])
    if "<|" in text:
        return None
    if check and check[0]=="result" and (not evidence or "["+evidence[1]+"]" not in check[1]):
        check = None
    if check and evidence:
        key, result, title = evidence.groups()
        assert [(k,s) for k,_,s in history(row) if k==key] == [(key,result)]
        prefix = re.match(r"^(?:小同学，|别灰心！|别急！|先别急！|别担心！)",text)
        target = f"之前那道“{title}”的题，你当时答{'对' if result=='正确' else '错'}了。"
        quote = SENTENCE.match(text)[0].strip()
        if check[0]=="process" and not UNSUPPORTED.search(quote):
            quote += SENTENCE.match(text[len(SENTENCE.match(text)[0]):])[0].strip()
    else:
        issue=math_issue(row,text)
        if not issue:
            return None
        target=row["teacher"][1]["content"].split("数学提示：")[-1].strip()
        prefix=None
        quote=issue[0].strip()
        key=row["public"][1]["content"].splitlines()[1]
        check=("math","请依据以下数学关系核对这一步。"+target)
    cut = 0
    if prefix:
        cut = next((i for i in range(1,min(12,len(draft))) if decode(draft[:i])==prefix[0]),0)
    if check[0]=="math":
        cut=next((j for j in range(min(len(draft),145)) if decode(draft[:j])==text[:issue.start()]),None)
        if cut is None:
            return None
    # The fresh draft is data, never a label. No unverified free-form correction enters CE.
    detail = check[1] if arm=="G" else GENERIC
    note = f"内部校对。待核草稿片段《{quote}》。{detail}从保留的开头接写，不提草稿、校对和题号。"
    return dict(kind=check[0],cut=cut,target=target,quote=quote,reason=check[1],
                note=note if arm in "GH" else None,source=key)

def revise(net,tok,row,draft,arm,index):
    from live import guard,generate,ids
    import torch
    stops = net.generation_config.eos_token_id
    stops = {stops} if isinstance(stops,int) else set(stops or [tok.eos_token_id])
    decode=lambda seq:tok.decode(seq,skip_special_tokens=True)
    change=plan(row,draft,decode,arm)
    info=dict(draft=draft,original=decode(draft),draft_stop=draft[-1] in stops,
              change=change,accepted=False,cut=0)
    if not change:
        return info,draft
    n=change["cut"]
    prefix=draft[:n]
    if arm=="F":
        correction=tok.encode(change["target"],add_special_tokens=False)
        assert decode(prefix+correction)==decode(prefix)+change["target"]
        info.update(accepted=True,cut=n)
        return info,prefix+correction
    prompt=ids(tok,private(row["public"],change["note"]))+prefix
    with guard(net):
        torch.manual_seed(731241+index)
        suffix=generate(net,tok,[prompt],192-n,stops,sample=True)[0]
    info.update(rewrite_prompt=prompt,suffix=suffix,seed=731241+index)
    if not decode(suffix).strip() or "<|" in decode(suffix):
        return info,draft
    info.update(accepted=True,cut=n)
    return info,prefix+suffix
