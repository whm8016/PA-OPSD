"""Exercise every selector and inspect data and layout using only the local report."""
from common import *
from playwright.sync_api import sync_playwright
def run(out,board='board01'):
    src=source(board)
    page_file=src/'LongTutor_第一路.html'
    sign(out,[page_file,src/'summary.json',src/'status.json'])
    page_data=read(src/'summary.json')
    text=page_file.read_text('utf8')
    assert all(s not in text for s in ['sample_id','person_id','http://','https://','sampleId','answer_key','student_id'])
    calls=[];errors=[];results=[]
    with sync_playwright() as pw:
        br=pw.chromium.launch(executable_path=os.environ.get('LONGTUTOR_CHROME'),headless=True)
        page=br.new_page(viewport=dict(width=1330,height=1000))
        page.on("pageerror",lambda e:errors.append(str(e)))
        def intercept(route):
            calls.append(route.request.url[:20]);route.abort()
        page.route('**/*',intercept)
        page.set_content(text)
        page.evaluate('document.fonts.ready')
        page.locator('#inspector').evaluate('el=>el.open=true')
        page.screenshot(path=out/'desktop.png')
        for width in (1330,390):
            page.set_viewport_size(dict(width=width,height=950))
            for view,config in enumerate(page_data):
                for split in ('dev','stage','train'):
                    for metric in ('loss','auc'):
                        sample=config[split]
                        record=page.evaluate("""args=>{
                            const item=s=>document.getElementById(s)
                            for(let k of ['view','split','stat'])item(k).value=String(args[k])
                            item('stat').dispatchEvent(new Event('change'))
                            const cells=k=>Array.from(item(k).rows,row=>Array.from(row.cells,z=>z.innerText))
                            const stocks=Array.from(document.querySelectorAll('#counts b'),z=>Number(z.innerText.replaceAll(',','')))
                            const pics=Array.from(document.images,z=>[z.complete,z.naturalWidth,z.naturalHeight])
                            return {values:cells('values'),cal:cells('cal'),counts:stocks,pics,width:document.body.scrollWidth,
                               source:item('source').textContent,inside:[...document.querySelectorAll('select')].every(n=>n.getBoundingClientRect().right<=window.innerWidth)}
                         }""",dict(view=view,split=split,stat=metric))
                        assert record['width']<=width+1 and record['inside'],(width,record['width'],view)
                        assert record['counts']==[sample[k] for k in ('n','people','errors','clusters','within_people')]
                        assert len(record['values'])==len(record['cal'])==len(sample['values'])
                        assert len(record['pics'])==3 and all(a and b>0 and c>0 for a,b,c in record['pics'])
                        for expect,actual,more in zip(sample['values'],record['values'],record['cal']):
                            assert actual[0].startswith(expect['label']) and more[0]==expect['label']
                            assert record['source'].endswith(expect['source'])
                            if expect[metric] is not None:
                                nums=actual[1:4]+actual[4].strip('[]').split(',')
                                for x,z in zip(expect[metric],nums,strict=True):
                                    assert abs(x-float(z.replace('−','-')))<5.1e-6 if x is not None else z.strip()=='—'
                            else:assert actual[1]=='—'
                            for x,z in zip(expect['calibration'],more[1:4],strict=True):
                                assert abs(x-float(z.replace('−','-')))<5.1e-5 if x is not None else z.strip()=='—'
                            if 'replaced' in expect:
                                assert list(map(int,more[4].replace(',','').split('/')))==expect['replaced']
                        results.append(dict(width=width,view=view,split=split,stat=metric,rows=len(record['values'])))
            if width==390:page.screenshot(path=out/'mobile.png')
        br.close()
    lines(out/'samples.jsonl',results)
    summary=dict(validated=len(results),rows=sum(x['rows'] for x in results),js_errors=errors,requests=calls)
    save(out/'verified.json',summary);print(summary)
    assert not calls and not errors
