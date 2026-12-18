"""Attach the stricter same-answer check without changing the archived predictions."""
from pathlib import Path
import sys
from .score import rows,load,digest,dump
def run(out):
    out.mkdir()
    root=out.parent
    grouped=rows(root/'pool01/panel.jsonl')
    joint=rows(root/'joint01/people.jsonl')
    source=root/'view01/七稿对照.html'
    text=source.read_text('utf8')
    head,*sections=text.split('<section data-id="')
    head=head.replace('</small>\n<nav>', '</small><div>另要求同一稿至少引用一道明确做对的旧题，且所引均无正误冲突，原稿 30 人，逐轮选稿 17 人。题号可核对仍不能保证类比成立。</div>\n<nav>')
    result=[head]
    for s,r,j in zip(sections,grouped,joint,strict=True):
        assert str(r['i'])==s.split('"')[0]==str(j['i'])
        if j['conflict']:
            s=s.replace('只引用答对题','同一旧题有正误两种记录，严格复核不计')
        s=s.replace('<div class="cards">','<p>同时满足数学有效与无冲突引用　原稿'+('通过' if j['success']['base'] else '未通过')+'，选中稿'+('通过' if j['success']['pick_live'] else '未通过')+'</p><div class="cards">')
        result.append(s)
    doc='<section data-id="'.join(result)
    assert doc.count('同时满足数学有效与无冲突引用')==86 and doc.count('同一旧题有正误两种记录')==1
    f=out/'七稿对照.html'
    f.write_text(doc,encoding='utf8')
    dump(out/'manifest.json',{str(k):digest(k) for k in [source,root/'joint01/people.jsonl',Path(__file__),f]})
if __name__=='__main__':run(Path(sys.argv[1]))
