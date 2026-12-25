from copy import deepcopy
from scripts.experiments.correction22 import R,read,sha,stepview


def test_source_and_locked_labels():
    data,files=stepview.load()
    assert len(data)==22 and len(files)>=10
    assert [x["n"] for x in data]==sorted(x["n"] for x in data)
    assert sum(len(x["ans"]) for x in data)==154
    assert sum(x["ans"]["review"]["mark"]=="P" for x in data)==10
    assert sum(x["ans"]["neutral"]["mark"]=="E" for x in data)==8
    assert files==read(R/"stepview01/verified.json")["inputs"]
    assert read(R/"stepqa01/verified.json")["document"]==sha(R/"stepview01/同前文七种接法.html")


def test_case_and_escape():
    rows,_=stepview.load()
    candy=deepcopy(next(z for z in rows if z["n"]==27))
    assert candy["old"]=="加" and candy["new"]=="乘"
    assert candy["ans"]["review"]["text"].startswith("相乘")
    assert not candy["ans"]["review"]["match"] and candy["ans"]["review"]["mark"]=="P"
    candy["ans"]["review"]["text"]="<b>hello</b>"
    candy["question"]="<script>oops()</script>"
    html=stepview.view(candy)
    assert "<script>" not in html and "&lt;b&gt;hello&lt;/b&gt;" in html
    assert 'id="s27"' in html and html.count("data-arm=")==7
