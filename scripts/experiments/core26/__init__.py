"""LongTutor EPI-OPSD: fixed SFT420, audited cached feedback, no automatic API calls."""
from pathlib import Path
from ..dk_teacher128 import R as DK, MATCH, BASE, PRE, PANEL, rows, sha, read, lines, dump, header, qid, card, hidden
from ..expert21 import ROOT as EXP, MODEL, ENDPOINT, EOS, engine, encode, prompt
from ..grounded42 import R as REV
from ..main24 import DEV as OLDDEV, REPORT, PINS
from ..dk_privilege25 import PORT,GPU

S=Path(__file__).resolve().parent
R=DK.parent/'core26_20261221_r1'
ARMS=('b0','b1','b2','b3','b4','b5','b6')
def rel(x):return str(Path(x).resolve().relative_to(Path.cwd())).replace(chr(92),'/')
def table(name):
    ls=(S/name).read_text('utf8').splitlines()
    d={int(l.split()[0]):l.split()[1:] for l in ls}
    assert len(ls)==len(d)
    return d
