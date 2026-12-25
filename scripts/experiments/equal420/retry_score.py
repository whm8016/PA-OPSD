"""Retry missing scores from the original Content ledger and combine both stages."""
import sys

from .prepare import RUN, read, rows, write
from .score import budget, deck, execute, last, summarize

TOTAL_CAP=230


def run(stage):
    original=RUN/"score01"
    initial=read(original/"summary.json")
    jobs=rows(original/"jobs.jsonl")
    previous=original/"calls"
    missing=[j for j in jobs if last(j,previous).get("scores") is None]
    assert len(missing)==140-initial["valid"]
    retries=RUN/"score02"
    retries.mkdir(exist_ok=True)
    cap=TOTAL_CAP-budget(previous)[0]
    assert len(missing)<=cap and initial["requests"]==budget(previous)[0]
    if missing:
        def batches(sc,refs):
            return [("equal_420_missing",missing)]
        execute(retries,cap,cap-len(missing),batches)
    current=retries/"calls"
    combined=RUN/"scores_final"
    combined.mkdir()
    ledger=combined/"calls"
    ledger.mkdir()
    for folder,suffix in ((previous,""),(current,"_retry")):
        for p in folder.iterdir():
            slot, version, extension = p.name.split(".")
            if suffix:
                version=f"{int(version)+10:02d}"
            with (ledger/f"{slot}.{version}.{extension}").open("xb") as stream:
                stream.write(p.read_bytes())
    old_config=read(original/"config.json")
    if missing:
        new_config=read(retries/"config.json")
        config_keys=set(old_config)-{"authorized","extra_cap"}
        assert all(old_config[k]==new_config[k] for k in config_keys)
    assert budget(ledger)[0]<=TOTAL_CAP
    write(combined/"config.json",{**old_config,"authorized":TOTAL_CAP,
                                  "extra_cap":TOTAL_CAP-140,"stages":["score01","score02"]})
    sc,refs=deck.source()
    answers=rows(RUN/stage/"result/generate/responses.jsonl")
    summarize(stage,combined,jobs,answers,refs)


if __name__=="__main__":
    run(sys.argv[1])
