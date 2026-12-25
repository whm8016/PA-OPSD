"""Full sentence checks to accompany the single-token public swap tests."""
from pathlib import Path
from ..tutor_transfer20 import O,P,FB,BASE,read,rows,lines,dump,sha,SRC as CORE,ROOT as TRANSFER
ROOT=O/"tutor_word20_20261220_r1"
SRC=Path(__file__).parent
PLAN=ROOT/"完整短句约定.md"
ARMS=("sft","b0","b1")
