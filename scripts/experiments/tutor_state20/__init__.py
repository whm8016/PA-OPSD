"""Replay earlier choices without reading the real tutoring answers or learning weights."""
from pathlib import Path
from ..tutor_retrieval20 import PINS, STATIC, RAW, PANEL
from ..tutor_loss20 import O, read, rows, dump, lines, sha

R=O/"tutor_state20_20261220_r1"
SRC=Path(__file__).parent
PLAN=R/"预案.md"
REBUILD=O/"tutor_loss20_20261220_r1/rebuild01"
METHODS=("personal","tag","branch","leaf","tag_form","recent","structure","branch_recent","branch_form")
K=(1,2,5,10,20,50,100)
NAMES=dict(personal="个人总体",tag="任一标签",branch="路径前三层",leaf="完整路径",
           tag_form="任一标签及同题型",recent="任一标签按七天衰减",structure="同运算及求解目标",
           branch_recent="前三层按七天衰减",branch_form="前三层及同题型")
