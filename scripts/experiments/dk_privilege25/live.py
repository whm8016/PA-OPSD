"""Review exactly the on-policy draft sampled before the current AdamW step."""
import hashlib
import json
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from ..dk_teacher128.inputs import validate
from ..dk_teacher128.teacher import service, campus_connection, critic
from . import R, SRC, FIT, sha, read, rows, dump, now

CACHE=R/"reviews"
PREFIX="\n本次教学草稿的审稿意见（仅供备课，先核对题面和历史。避免引文中的错误，不要提及审稿）\n"

def install(p):
    shutil.copyfile(SRC/"relay.py",p/"relay.py")
    path=p/"learn.py"
    source=path.read_text("utf8")
    needle="    ss = bridge.sample(model, tok, ps, 192, False)"
    assert source.count(needle)==1
    source=source.replace(needle,needle+"\n    from relay import apply_notes\n    apply_notes(rows, ss, tok, number)")
    compile(source,"learn.py","exec")
    path.write_text(source,encoding="utf8",newline="\n")

def messages(x,y):
    prompt=critic(x,y["reply"])
    prompt[-1]["content"] += ("\n修改时第二栏逐字摘录一处连续原文。历史只证明答对或答错，不证明方法、速度或错因。"
        "先自己验算，避免将正确的中间步骤误判为代答。遇到缺图或截断只判断确有证据的内容。")
    return prompt

def key(prompt):
    return hashlib.sha256(json.dumps(prompt,ensure_ascii=False).encode()).hexdigest()

def parse(x,y):
    digest=key(messages(x,y))
    file=CACHE/(digest+".json")
    reply=read(file)
    assert reply["model"]=="deepseek-v4-flash"
    opt=reply["choices"][0]
    raw=(opt["message"]["content"] or "").strip()
    use=opt["finish_reason"]=="stop" and "<|" not in raw and len(raw)<260 and validate(raw,y["reply"])
    quote=re.split("[｜|]",raw,maxsplit=2)[1].strip().strip('“”「」"‘’') if use else ""
    use=use and quote in y["reply"]
    return dict(id=x["id"],key=digest,note=PREFIX+raw if use else "",used=bool(use),
                status=opt["finish_reason"],response=sha(file))

def evaluate(client,provider,x,y):
    prompt=messages(x,y)
    digest=key(prompt)
    final=CACHE/(digest+".json")
    if not final.exists():
        for attempt in range(3):
            name=CACHE/f"{digest}_{attempt}"
            if name.with_suffix(".claim").exists():
                continue
            assert len(list(CACHE.glob("*.claim")))<152
            dump(name.with_suffix(".claim"),dict(id=x["id"],key=digest,messages=prompt,start=now(),
                model=provider.model,url=provider.url,temperature=0,max_tokens=512))
            try:
                result=client.chat.completions.create(messages=prompt,model=provider.model,
                    temperature=0,max_tokens=512,extra_body={"thinking":{"type":"disabled"}})
            except Exception as e:
                status=getattr(e,"status_code",None)
                dump(name.with_suffix(".error"),dict(status=status,kind=type(e).__name__))
                if status in (401,403):
                    raise RuntimeError("authentication failed") from None
                time.sleep(35 if status==429 else 4)
                continue
            dump(name.with_suffix(".json"),result.model_dump(mode="json"))
            shutil.copyfile(name.with_suffix(".json"),final)
            break
    return parse(x,y)

def serve(job,s,dest):
    CACHE.mkdir(exist_ok=True)
    folder=job/"live"
    folder.mkdir(exist_ok=True)
    data=rows(FIT)
    client,provider=service()
    short=read(job/"payload/bind.json")["smoke"]
    with campus_connection(),ThreadPoolExecutor(4) as pool:
        for i in range(1,2 if short else 33):
            request=f"request_{i:02}.json"
            answer=f"review_{i:02}.json"
            if (folder/answer).exists():
                status=s.ssh(s.identity()+f"cd {dest}; if test -e {answer}; then sha256sum {answer}; fi")
                if status.startswith(sha(folder/answer)):
                    continue
            deadline=time.monotonic()+15000
            while time.monotonic()<deadline:
                try:
                    status=s.ssh(s.identity()+f"""cd {dest}
for attempt in $(seq 1 35); do
  if test -e exitcode; then echo DONE; break; fi
  if test -e result/{request}; then cat result/{request}; break; fi
  sleep 1
done""")
                except RuntimeError:
                    time.sleep(5)
                    continue
                if status.strip()=="DONE":
                    return
                if status:
                    break
                time.sleep(2.5)
            else:
                raise TimeoutError(request)
            batch=json.loads(status)
            assert len(batch)==4
            f=folder/request
            if not f.exists():
                f.write_bytes(status.encode())
            assert read(f)==batch
            items=data[4*i-4:4*i]
            futures=[]
            for x,y in zip(items,batch,strict=True):
                assert x["id"]==y["id"]
                if futures and not (CACHE/(key(messages(x,y))+".json")).exists():
                    time.sleep(2.3)
                futures.append(pool.submit(evaluate,client,provider,x,y))
            records=[future.result() for future in futures]
            payload=dict(request=sha(f),entries=records)
            if not (folder/answer).exists():
                dump(folder/answer,payload)
            assert read(folder/answer)==payload
            for retry in range(5):
                try:
                    s.scp(folder/answer,s.host+":"+dest+"/"+answer+".part")
                    s.ssh(s.identity()+f"cd {dest}; echo '{sha(folder/answer)}  {answer}.part' | sha256sum -c -; mv {answer}.part {answer}")
                    break
                except RuntimeError:
                    if retry==4:
                        raise
                    time.sleep(4)
            print("batch review",i,sum(x["used"] for x in records),now(),flush=True)

def reconstruct(job,roll):
    from ..tutor_harness20.design import tokenizer
    data=rows(FIT)[:len(roll)]
    for i in range(1,len(roll)//4+1):
        req=job/"result"/f"request_{i:02}.json"
        decision=job/"result"/f"review_{i:02}.json"
        assert all(sha(job/"live"/x.name)==sha(x) for x in (req,decision))
        approved=read(decision)
        assert approved["request"]==sha(req)
        for j,(sample,record) in enumerate(zip(read(req),approved["entries"],strict=True)):
            k=(i-1)*4+j
            assert sample["id"]==roll[k]["id"]==data[k]["id"]
            assert sample["tokens"]==roll[k]["tokens"]
            assert sample["reply"]==tokenizer().decode(sample["tokens"],skip_special_tokens=True)
            assert parse(data[k],sample)==record
            data[k]["teacher"][-1]["content"]+=record["note"]
    return data
