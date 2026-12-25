"""Fixed-teacher evidence and student evolution, LongTutor 2026-12-18."""
from pathlib import Path
DIR=Path(__file__).resolve().parent
BASE=Path('outputs/pa_opsd')
ROOT=BASE/'opd_evolution_research/20261218_r1'
DATA=Path('data/pa_opsd/opd_evolution_research')
PARENT=BASE/'grounded_opd_bupt_20261215_r1/uniform'
PANEL=PARENT.parent/'panel01/inputs'
START='d4af9ecd9dc0febf5244995511b476e507efcb4f88eeefb5ed496cca722ac2f0'
TOK=Path('data/models/qwen2.5-7b-instruct-a09a354/tokenizer.json')
