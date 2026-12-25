from fontTools.ttLib import TTFont
from fontTools import subset
from fontTools.varLib.instancer import instantiateVariableFont
from pathlib import Path
from io import BytesIO
from base64 import b64encode
import re,os
from html import unescape
root=Path(__file__).resolve().parent
def styles(s):
    css=''
    src=os.environ.get('NOTO_SC','C:/Windows/Fonts/NotoSansSC-VF.ttf')
    f=TTFont(src)
    letters=''.join(re.findall('<text [^>]*>(.*?)</text>',s))
    opts=subset.Options()
    opts.layout_features=[]
    sub=subset.Subsetter(options=opts)
    sub.populate(text=unescape(letters+' -0123456789.'))
    sub.subset(f)
    for weight in sorted(set(int(w) for w in re.findall('font-weight="([0-9]+)"',s))):
        inst=instantiateVariableFont(f,{'wght':weight},inplace=False)
        for rec in inst["name"].names:
            if rec.nameID in (4,6):
                rec.string=f"FigureSC-W{weight}".encode(rec.getEncoding())
        buf=BytesIO()
        inst.save(buf)
        encoded=b64encode(buf.getvalue()).decode()
        css+=f"@font-face{{font-family:'Noto Sans SC';font-weight:{weight};src:url(data:font/ttf;base64,{encoded}) format('truetype');}}"
    return css
