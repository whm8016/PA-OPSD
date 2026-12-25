"""Make an offline, ID-free reviewer. The preliminary read is kept separate from final evidence."""
from . import *
from .arbiter import reviewer,notes,apply_reading,compose
from .edition import row_records
from .anchors import anchors
import os,sys

def archive(path,content):
    if not path.exists():path.write_text(content,encoding='utf8')
    assert path.read_text('utf8')==content,path
    return sha(path)

def stripped(r):
    safe={k:r[k] for k in ('i','q','source','strategy','prior','topic','picture','header','body','tags','length',
                  'card','cited','proposed','notes','edits','transfer','method','skip','proof','samples')}
    safe['reserved_from_old']={k:{'same_sentences':a['same_sentences']} for k,a in r['reserved_from_old'].items()}
    if 'reviews' in r:safe['reviews']=r['reviews']
    if 'release' in r:
        a=r['release']
        safe['release']=dict(a,length={'R3':len(ids(a['R'])),'T3':len(ids(a['T']))})
    if 'backcheck' in r:safe['backcheck']=r['backcheck']
    assert 'id' not in safe and 'public' not in safe and 'teacher' not in safe
    assert sorted(safe['body'])==sorted(safe['tags'])==sorted(safe['length'])
    return safe

def build(data,dest,final):
    message=('两轮匿名判读和原始证据复核已完成。结论限于这批材料，未进行新一轮模型训练或首答评分。' if final else
            '本地逐条核对的候选稿，匿名复核尚未完成。标签和文字以终审结果为准。未进行新训练。')
    images=read(R/'figures01/registry.json')
    img={}
    for v in images:
        assert sha(v['file'])==v['sha'] and Path(v['file']).suffix=='.png'
        img[v['name']]=Path(os.path.relpath(v['file'],R)).as_posix()
    assert dest.parent==R
    packet=dict(message=message,rows=[stripped(t) for t in data],img=img,final=final)
    assert len(packet['rows'])==128
    if final:
        earlier=R/'lineage01/people.jsonl'
        checked=R/'package_check02/inputs.jsonl'
        for f in (earlier,checked):assert sha(f)==read(f.parent/'manifest.json')[f.name]
        for x,w,u in zip(packet['rows'],rows(earlier),rows(checked),strict=True):
            assert u['i']==w['i']==x['i'] and u['q']==w['q']==x['q']
            new=x.get('release',{})
            assert u['ce']==digest(new.get('R',x['body']['R3']))
            assert u['teacher']==digest(new.get('T',x['body']['T3']))
            x['method']=u['method']
            x['lineage']={k:w[k] for k in ('R0','T0','batch','position','direct_first','public_equal')}
        assert sum(t['method']=='unchanged' for t in packet['rows'])==4
    body=json.dumps(packet,separators=(',',':'),ensure_ascii=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    template=SRC/'reader.html' if final else R/'reader01/reader.html'
    if not final:assert sha(template)==read(template.parent/'manifest.json')['files']['reader.html']
    page=template.read_text('utf8').replace('@@PACK@@',body)
    for c in cases():
        assert c['id'] not in page
    return archive(dest,page)

def demo():
    before=reviewer()
    post=reviewer()
    for (i,k),v in notes(1).items():post[i][k]=apply_reading(post[i][k],v['action'])
    draft=compose()
    pack,ck,items,details,sm=row_records(draft,list(post.values()),before,rows(R/'blind1/texts.jsonl'),anchors(post))
    return items

def probe(path,final):
    from playwright.sync_api import sync_playwright
    errors=[]
    external=[]
    with sync_playwright() as api:
        b=api.chromium.launch(channel='chrome',headless=True)
        page=b.new_page(viewport={'width':1360,'height':900})
        page.set_default_timeout(3500)
        page.on('pageerror',lambda ex:errors.append(str(ex)))
        page.on('request',lambda q:external.append(q.url) if not q.url.startswith('file:') else None)
        page.goto(path.resolve().as_uri())
        assert not errors,errors
        assert '109' in page.locator('#who').inner_text()
        assert '很快' in page.locator('[data-role=R0]').text_content()
        assert '很快' not in page.locator('[data-role=R3]').text_content()
        page.locator('#q').fill('2288')
        assert page.locator('#list button').count()>=2
        page.locator('#key').select_option("1")
        page.locator('#q').fill('')
        assert page.locator('#list button').count()==17
        page.locator('#index').fill("78")
        page.locator('#go').click()
        page.locator('button[data-t="2"]').click()
        assert '11' in page.locator('[data-role=R2]').text_content()
        assert '10' in page.locator('[data-role=R3]').text_content()
        page.locator('button[data-t="1"]').click()
        assert '牛奶' in page.locator('[data-role=T3]').text_content()
        assert page.locator('#reports').is_visible()==final
        if final:
            assert page.evaluate("()=>data.filter(x=>x.method==='unchanged').map(x=>x.i)")==[5,7,39,93]
            assert page.evaluate("()=>data.filter(x=>x.lineage.T0.some(m=>m.tag==='P'&&m.line_in_ce)).length")==24
            page.evaluate('()=>jump(42)')
            page.locator('#lineage summary').click()
            assert '很快就算出了' in page.locator('#earlier').inner_text()
            assert '第一轮未留' in page.locator('#earlier').inner_text()
            page.evaluate('()=>jump(4)')
            assert '第一轮也实测到' in page.locator('#earlier').inner_text()
            page.locator('#lineage summary').click()
            page.evaluate('()=>jump(3)')
            assert '局部改动' in page.locator('#meta').inner_text()
            page.locator('#reports summary').click()
            assert '匿名判断' in page.locator('#judge').inner_text()
            for i in (37,74):
                page.evaluate('i=>jump(i)',i)
                page.locator('button[data-t="0"]').click()
                assert '答对' not in page.locator('[data-role=R3]').text_content()
                assert '答对' in page.locator('#recheck').text_content()
                page.locator('button[data-t="1"]').click()
                assert '当次正确' not in page.locator('[data-role=T3]').text_content()
                assert '不评价当时的表现' in page.locator('[data-role=T3]').text_content()
            page.evaluate('()=>jump(79)')
            page.locator('button[data-t="0"]').click()
            assert '20和11' in page.locator('[data-role=R3]').text_content()
            assert '旧题指代' in page.locator('#recheck').text_content()
            page.locator('button[data-t="1"]').click()
            assert '20和11' in page.locator('[data-role=T3]').text_content()
            page.evaluate('()=>jump(36)')
            page.locator('button[data-t="0"]').click()
            assert '686' not in page.locator('[data-role=R3]').text_content()
            assert '薇儿往返' in page.locator('[data-role=R3]').text_content()
            page.evaluate('()=>jump(78)')
        page.locator('#prev').click()
        assert '77' in page.locator('#who').inner_text()
        page.locator('#next').click()
        page.locator('#key').select_option("3")
        assert page.locator('#list button').count()>0
        page.locator('#src').select_option("expert")
        page.locator('#pic').select_option("1")
        page.locator('#reset').click()
        page.locator('#index').fill("13")
        page.locator('#index').press('Enter')
        page.locator('button[data-t="0"]').click()
        assert '1835' in page.locator('#who').inner_text()
        assert not page.evaluate("document.documentElement.scrollWidth>innerWidth")
        page.screenshot(path=str(path.parent/('终审页面.png' if final else '候选页面.png')))
        page.set_viewport_size({'width':390,'height':844})
        assert not page.evaluate("document.documentElement.scrollWidth>innerWidth")
        check=page.evaluate("""()=>{
          let bad=[];
          for(const x of data){
            current=x.i;tab=x.i%5;home();
            if(document.documentElement.scrollWidth>innerWidth)bad.push('overflow'+x.i);
            for(const k of ['R0','T0','R1','R2','T2','R3','T3']){
              const d=document.createElement('div');d.innerHTML=makePanel(x,k);
              const expected=x.release && (k==='R3'||k==='T3')?x.release[k[0]]:x.body[k];
              if(d.querySelector('.transcript').textContent!==expected.replaceAll('\\r\\n','\\n'))bad.push(k+x.i)
            }
          }
          return bad;
        }""")
        assert not check,check[:10]
        b.close()
    assert not errors and not external,(errors,external)
    return dict(rows=128,docs=7*128,tabs=5,desktop='1360x900',phone='390x844',external=0,errors=0,source=sha(path))

if __name__=='__main__':
    assert __debug__
    final=sys.argv[1]=='final'
    dest=R/('逐人对照.html' if final else '候选逐人对照.html')
    if final:data=rows(R/'final01/cases.jsonl')
    else:data=demo()
    print(build(data,dest,final))
    print(probe(dest,final))
