"""Use an isolated headless local page, disallow network. Verify filters and every stored record."""
from playwright.sync_api import sync_playwright
import sys
from . import R,read,rows,dump,sha

def test(home,out):
    out.mkdir()
    p=home/'逐人对照.html'
    assert sha(p)==read(home/'explorer.json')['html']
    with sync_playwright() as tool:
        b=tool.chromium.launch(headless=True)
        page=b.new_page(viewport=dict(width=1420,height=1050))
        page.set_default_timeout(5000)
        errors=[];net=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.on('request',lambda req:net.append(req.url) if not req.url.startswith('file:') else None)
        page.route('http**/*',lambda route:route.abort())
        page.goto(p.resolve().as_uri())
        assert not errors,errors
        assert '2019' in page.inner_text('#body')
        page.screenshot(path=out/'训练.png',full_page=True)
        page.click('button[data-j="78"]')
        assert '11' in page.inner_text('#body') and '把5盒和7盒' in page.inner_text('#body')
        page.locator('summary').nth(1).click()
        assert '严格在先' in page.inner_text('#body')
        assert page.input_value('#goto')=='78'
        page.click('#next')
        assert page.input_value('#goto')=='79'
        page.select_option('#filter','nil')
        assert '29 / 128' in page.inner_text('#count')
        page.select_option('#filter','all')
        page.fill('#search','夹带不存在的四千道题')
        assert '0 / 128' in page.inner_text('#count')
        page.click('#history')
        assert '4143' in page.inner_text('#body') and '原卡' in page.inner_text('#aggregate')
        assert '62 / 128' in page.inner_text('#aggregate') and '72 / 128' in page.inner_text('#aggregate')
        page.screenshot(path=out/'旧题.png',full_page=True)
        page.select_option('#filter','gain')
        assert '10 / 128' in page.inner_text('#count')
        page.select_option('#former','math_card')
        assert '0 / 128' in page.inner_text('#count')
        page.select_option('#latter','math_full')
        assert '9 / 128' in page.inner_text('#count')
        page.click('#flip')
        assert '5 / 128' in page.inner_text('#count')
        page.click('button[data-j="78"]')
        page.click('#sameDemo')
        assert '把5盒和7盒' in page.inner_text('#body')
        page.select_option('#filter','bad')
        assert '56 / 128' in page.inner_text('#count')
        page.click('button[data-j="34"]')
        page.locator('summary').first.click()
        assert '准确地把对角线乘起来' in page.inner_text('mark.diff')
        if 'check' in read(home/'explorer.json').get('extra',{}):
            body=page.inner_text('#body')
            assert '每词元平均对数概率' in body and 'undefined' not in body
            if '另配一般提醒' in body:
                page.locator('summary').nth(1).click()
                assert '答题记录没有操作步骤和速度' in page.inner_text('#body')
                page.screenshot(path=out/'教师前向.png',full_page=True)
        page.click('#dev')
        assert '4 种选择' in page.inner_text('#body')
        page.screenshot(path=out/'开发.png',full_page=True)
        page.select_option('#filter','text')
        assert '86 / 140' in page.inner_text('#count')
        page.select_option('#filter','img')
        assert '54 / 140' in page.inner_text('#count')
        prior=page.input_value('#left')
        page.click('#swap')
        assert page.input_value('#right')==prior
        v=read(home/'stats.json')
        for key in v['groups']:
            page.select_option('#right',key)
            assert page.input_value('#right')==key
        if 'context' in read(home/'explorer.json').get('extra',{}):
            page.select_option('#left','b')
            page.select_option('#filter','off')
            assert '62 / 140' in page.inner_text('#count')
            page.select_option('#filter','high')
            assert '32 / 140' in page.inner_text('#count')
            page.select_option('#filter','days')
            assert '38 / 140' in page.inner_text('#count')
            page.goto(p.resolve().as_uri()+'#dev-18-b-'+('clean' if 'clean'in v['groups'] else 'a'))
            page.wait_for_function("document.getElementById('goto').value==='18'")
            page.locator('summary').first.click()
            assert '1106' in page.inner_text('#body') and '仅与当前题同刻' in page.inner_text('#body')
            assert page.input_value('#left')=='b' and '2233' in page.inner_text('#body')
            if 'recall' in read(home/'explorer.json')['extra']:
                page.locator('summary').nth(1).click()
                assert '交换后偏向' in page.inner_text('#body') and '原卡偏向' in page.inner_text('#body')
            page.screenshot(path=out/'记忆证据.png',full_page=True)
            page.locator('summary',has_text='读稿时记录的理由').click()
            assert '误称2233准确' in page.inner_text('#body') and 'b　旧示范 + OPSD' in page.inner_text('#body')
            page.click('button[data-j="20"]')
            assert '至少已过 237 天' in page.inner_text('#body')
            if 'reasons' in read(home/'explorer.json')['extra']:
                page.goto(p.resolve().as_uri()+'#dev-105-clean-cleance')
                page.wait_for_function("document.getElementById('goto').value==='105'")
                page.locator('summary',has_text='裁判给出这个分数的理由').click()
                assert '错误描述可能不准确' in page.inner_text('#body') and 'History Utilization' in page.inner_text('#body')
                assert '55×65' in page.inner_text('#body') and r'\left(' not in page.inner_text('#body')
                page.screenshot(path=out/'裁判和记录.png',full_page=True)
                page.select_option('#filter','vs')
                assert '18 / 140' in page.inner_text('#count') and '允许不引旧题' in page.inner_text('#body')
                page.click('#swap')
                assert '4 / 140' in page.inner_text('#count')
                page.select_option('#filter','back')
                assert '18 / 140' in page.inner_text('#count')
        page.select_option('#filter','all')
        page.set_viewport_size(dict(width=390,height=900))
        result=page.evaluate("""() => {
            let wrong=[],seen=0;
            for(const t of [true,false]){
                setup(t);
                for(let i=1;i<=group().length;i++){
                    ix=i;render();seen++;
                    const a=document.getElementById('body');
                    if(!a.querySelector('h2')?.textContent.includes('第 '+i+' 人') ||
                       a.querySelectorAll('.article').length<(t?4:2) ||
                       document.documentElement.scrollWidth>innerWidth+1) wrong.push([t,i,document.documentElement.scrollWidth]);
                }
            }
            setup(true,12,true);
            let searches=0;
            for(const key of Object.keys(plans)){
                $('latter').value=key;
                for(let i=1;i<=128;i++){
                    ix=i;render();searches++;
                    if(!document.getElementById('sameDemo') || document.documentElement.scrollWidth>innerWidth+1) wrong.push([key,i,document.documentElement.scrollWidth]);
                }
            }
            return {seen,wrong,searches}
        }""")
        page.click('#fit')
        page.click('button[data-j="109"]')
        page.screenshot(path=out/'手机.png',full_page=True)
        page.goto(p.resolve().as_uri()+'#history-36')
        page.wait_for_function("document.getElementById('goto').value==='36'")
        assert '686' in page.inner_text('#body') and '三段' in page.inner_text('#body')
        page.goto(p.resolve().as_uri()+'#dev-139')
        page.wait_for_function("document.getElementById('goto').value==='139'")
        assert '相差 12 块' in page.inner_text('#body')
        assert not errors and not net and result['seen']==268 and result['searches']==1024 and not result['wrong'],(errors,net,result)
        dump(out/'view.json',dict(html=sha(p),errors=errors,network=net,verified=result,groups=v['groups']))
        print(result)
        b.close()
if __name__=='__main__':
    folder,sub=sys.argv[1:]
    assert folder.isalnum() and sub.isalnum()
    test(R/folder,R/folder/sub)
