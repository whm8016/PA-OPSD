from .cardpool import *
from ..clean420.verify import TOK
from transformers import AutoTokenizer
from playwright.sync_api import sync_playwright
import sys
def main(out):
    a=D/sys.argv[2]
    data=read(a/'status.json')['digests']
    for f in ('order_public.jsonl','order_audit.jsonl','cases.jsonl'):assert sha(a/f)==data[f]
    audit=list(rows(V/'freeze03/audit.jsonl'))
    samples=list(rows(V/'ready01/inputs/sft420.jsonl'))
    tok=AutoTokenizer.from_pretrained(str(TOK),local_files_only=True)
    order=[p['public']for p,x in zip(rows(a/'order_public.jsonl'),rows(a/'order_audit.jsonl'),strict=True)if x['i']==13]
    assert len(order)==6 and order[0]==samples[12]['public']
    s=samples[12]['content'];tokens=tok.encode(s,add_special_tokens=False)+[tok.eos_token_id]
    assert tok.decode(tokens[:-1])==s
    demo=[]
    for j,t in enumerate(tokens):
        if j==len(tokens)-1:demo.append([s,'结束符',t]);continue
        if '�' in tok.decode(tokens[:j+1]) or '�' in tok.decode(tokens[:j]):continue
        demo.append([tok.decode(tokens[:j]),tok.decode(t),t])
    output=dict(order=order,target=s,demo=demo,n=len(tokens),cases=list(rows(a/'cases.jsonl')))
    dump(out/'config.json',dict(script=sha(Path(__file__)),input=data,tokenizer=str(TOK)))
    template=Path(__file__).with_suffix('.html')
    page=template.read_text(encoding='utf8').replace('/*DATA*/',json.dumps(output,ensure_ascii=False).replace('<','\\u003c'))
    dest=out/'三道旧题怎么选.html'
    dest.write_text(page,encoding='utf8')
    with sync_playwright()as api:
        with api.chromium.launch(headless=True,channel='chrome') as b:
            for w in [390,1280]:
                p=b.new_page(viewport=dict(width=w,height=920));err=[]
                p.on('pageerror',lambda e:err.append(str(e)))
                p.goto(dest.resolve().as_uri())
                for i in range(6):
                    assert p.locator('.card').count()==3
                    p.locator('[data-id="770"]').click()
                    assert '命中' in p.inner_text('#message')
                    p.click('#shuffle')
                p.click('#next')
                p.select_option('#split','dev')
                assert p.locator('tbody tr').count()==140
                assert not err and p.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
    return dict(html=sha(dest),template=sha(template),tested=[390,1280],gpu=False,api=0)
if __name__=='__main__':run(main)
