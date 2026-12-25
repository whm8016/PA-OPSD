"""Test all filters against the paired table without a network or a user browser session."""
from .common import *
from playwright.sync_api import sync_playwright
def run(out,stage):
    f=use(stage,'新题对照.html')
    info=read(use(stage,'info.json'));assert info['sha']==sha(f)
    table=read(use(info['source'],'counts.json'))
    items=rows(use(stage,'samples.jsonl'))
    checks=[];err=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True)
        try:
            ctx=browser.new_context(offline=True,viewport={'width':1380,'height':1040})
            page=ctx.new_page();page.on('pageerror',lambda x:err.append(str(x)))
            page.goto(f.absolute().as_uri())
            def count():return page.locator('#pick option').count()
            def choose(sel,val):page.select_option('#'+sel,val)
            def width():return page.evaluate('document.documentElement.scrollWidth<=innerWidth')
            assert not err and count()==140 and len(items)==140 and width(),err
            assert 'undefined' not in page.locator('body').inner_text()
            if info.get('natural','none')!='none':
                assert page.locator('#twincase option').count()==10
                page.locator('#neighbors > summary').click()
                assert '正文逐字相同' in page.locator('#twinintro').inner_text()
                assert '3814 错' in page.locator('#firststudent').inner_text()
                assert '3814 对' in page.locator('#nextstudent').inner_text()
                page.screenshot(path=str(out/'twins.png'),full_page=True)
                twins=rows(use(info['natural'],'samples.jsonl'));pairs=[x for x in twins if x['comparable']]
                vocab={x['idx']:x for x in items}
                for i,z in enumerate(pairs):
                    choose('twincase',str(i))
                    model=page.locator('#twinmodel').input_value()
                    for dest,letter in [('firststudent','i'),('nextstudent','j')]:
                        assert page.locator('#'+dest+' .content').text_content()==(vocab[z[letter]]['arms'][model]['contents'] or '〔空输出〕')
                    assert width()
                for v in info['arms']:
                    if v.endswith('@J'):
                        choose('twinmodel',v)
                        assert page.locator('#nextstudent .content').text_content()==(vocab[pairs[-1]['j']]['arms'][v]['contents'] or '〔空输出〕')
                page.set_viewport_size({'width':390,'height':840})
                assert width()
                page.locator('#neighbors > summary').click()
                page.set_viewport_size({'width':1380,'height':1040})
            for name,n in [('new',72),('text',86),('image',54),('math',22),('any',140)]:
                choose('scope',name);assert count()==n
            if info.get('structure','none')!='none':
                for name,n in [('coded',19),('visible',17),('strict',3),('pure',47),('any',140)]:
                    choose('scope',name);assert count()==n,(name,count())
            for a in info['arms']:
                choose('b',a)
                assert count()==140
                ix=page.locator('#pick').input_value()
                r=next(x for x in items if str(x['idx'])==ix)
                assert page.locator('#right .content').text_content()==(r['arms'][a]['contents'] or '〔空输出〕')
                assert width()
            for seed in ('42','314'):
                for k in ('fixed','neutral'):
                    a=k+'_'+seed+'@H'; b=('live' if k=='fixed' else 'lesson')+'_'+seed+'@H'
                    if a not in info['checked'] or b not in info['checked']:continue
                    choose('a',a);choose('b',b)
                    row=table['diffs'][b+'-'+a]['text']
                    for flag in ('gain','loss'):
                        choose('filter',flag)
                        assert count()==row[flag]['finished']
                        assert page.locator('#empty').is_visible()==(count()==0)
                        checks.append(dict(a=a,b=b,indicator=flag,count=count()))
                        if count() and seed=='42' and k=='fixed':
                            page.screenshot(path=str(out/(flag+'.png')),full_page=True)
                    page.locator('#clear').click()
            assert checks and count()==140
            if info.get('claims','none')!='none':
                claims=read(use(info['claims'],'counts.json'))
                for v in ('H','J'):
                    for seed in ('42','314'):
                        a=f'neutral_{seed}@{v}';b=f'lesson_{seed}@{v}'
                        if b not in claims['totals']:continue
                        choose('a',a);choose('b',b)
                        d=claims['pairs'][b+'-'+a+'-all'];dt=claims['pairs'][b+'-'+a+'-text']
                        for x,n in [('removed',d['decrease']['unsupported']),('added',d['increase']['unsupported']),
                            ('jointgain',dt['increase']['joint']),('jointloss',dt['decrease']['joint']),
                            ('unsupported',claims['totals'][b]['all']['unsupported'])]:
                            choose('filter',x)
                            assert count()==n,(x,count(),n)
                            checks.append(dict(a=a,b=b,indicator=x,count=count()))
                            if x=='removed' and n and seed=='42' and v=='J':
                                assert '记录未支持' in page.locator('#left').inner_text()
                                page.screenshot(path=str(out/'assertion.png'),full_page=True)
                        page.locator('#clear').click()
            if info.get('content','none')!='none':
                tally=read(use(info['content'],'summary.json'))['deltas']
                for btn,label in [('distill','live-fixed'),('direct','live-ce'),('origin','lesson-live'),('evolution','lesson-neutral')]:
                    page.locator('#'+btn).click()
                    assert count()==28
                    v=tally[label]['all']
                    assert f"{v['n']} / 28" in page.locator('#bar').inner_text()
                    for k,y in [('up','gain'),('down','loss'),('flat','tie'),('ofail','failed')]:
                        choose('filter',k)
                        assert count()==v[y],(btn,k,count(),v[y])
                        checks.append(dict(pair=label,indicator=k,count=count()))
                        if k=='ofail' and count():assert page.locator('#inspect .nograde').count()>=1
                    choose('filter','all')
                    ix=page.locator('#pick').input_value()
                    row=next(h for h in items if str(h['idx'])==ix)
                    for arm,side in [('a','left'),('b','right')]:
                        model=page.locator('#'+arm).input_value()
                        z=row['arms'][model]['grade']
                        if z['scores']:
                            page.locator('#'+side+' .grade summary').click()
                            assert page.locator('#'+side+' .grade .reason').text_content()==(z['reason'] or '未返回理由')
                    assert width()
                    if btn=='evolution':
                        page.screenshot(path=str(out/'content.png'),full_page=True)
                        page.set_viewport_size({'width':390,'height':840})
                        assert width()
                        page.set_viewport_size({'width':1380,'height':1040})
                page.locator('#clear').click()
            if info.get('past','none')!='none':
                past=read(use(info['past'],'report.json'))['stats']
                for name in ('live_42@J','live_314@J','lesson_42@J'):
                    if name not in past:continue
                    choose('b',name)
                    for k,y in [('pastbad','mistake'),('distant','day_all')]:
                        choose('filter',k)
                        assert count()==past[name][y]
                        checks.append(dict(arm=name,indicator=k,count=count()))
                        if count() and k=='pastbad':assert '数量关系有误' in page.locator('#right').inner_text()
                    page.locator('#clear').click()
            page.locator('#clear').click()
            for q in ('#10','＃10','样本 10','idx9','下标 9'):
                page.locator('#search').fill(q)
                assert count()==1 and page.locator('#pick').input_value()=='9'
                assert '样本 10（下标 9）' in page.locator('#flags').inner_text()
            page.locator('#clear').click()
            if info.get('praise','none')!='none':
                choose('a','neutral_42@J');choose('b','lesson_42@J')
                for f,n in [('removedPraise',13),('praiseError',9)]:
                    choose('filter',f)
                    assert count()==n and page.locator('#right .praise').count()==1
                    checks.append(dict(arm='lesson_42@J',indicator=f,count=count()))
                page.locator('#clear').click()
                page.locator('#search').fill('#10')
                assert '旧题 3814 展示的结果为答错' in page.locator('#right .praise').text_content()
                page.locator('#search').fill('#106')
                assert '旧题 3814 展示的结果为答对' in page.locator('#right .praise').text_content()
                page.locator('#clear').click()
            for btn,l,r in [('neutralLive','nlive_42@H','live_42@H'),('neutralFixed','nfixed_42@H','fixed_42@H'),
                            ('opener','lesson_42@A','lesson_42@B'),('targeted','lesson_42@T','lesson_42@J')]:
                if l not in info['arms']:continue
                page.locator('#'+btn).click()
                assert count()==140 and page.locator('#a').input_value()==l and page.locator('#b').input_value()==r
                assert width()
                checks.append(dict(shortcut=btn,a=l,b=r))
            page.locator('#search').fill(items[0]['q'])
            assert count()==sum(x['q']==items[0]['q'] for x in items)
            page.locator('#clear').click();page.locator('#swap').click()
            choose('a','fixed_42@H');choose('b','live_42@H');choose('filter','loss')
            if not count():choose('filter','all')
            page.set_viewport_size({'width':390,'height':840})
            page.locator('#left details summary').click()
            assert page.locator('#left pre').first.is_visible() and width() and not err,err
            page.screenshot(path=str(out/'mobile.png'),full_page=True)
            lines(out/'samples.jsonl',checks)
            write(out/'verified.json',dict(stage=stage,engine=browser.version,offline=True,api=0,steps=0,
                 configurations=len(info['arms']),errors=err,verified=checks))
            print(len(checks),'paired filters, desktop and mobile passed')
        finally:browser.close()
