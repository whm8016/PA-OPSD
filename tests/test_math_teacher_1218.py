"""Offline regression tests. No network, model loads, consumer API, or generated verdicts."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
import pytest
from tokenizers import Tokenizer
from scripts.experiments.study_cards.math_teacher import ROOT
from scripts.experiments.study_cards.math_teacher.blind import key
from scripts.experiments.study_cards.math_teacher.routes import diagnostics,LABELS
from scripts.experiments.study_cards.math_teacher.state_fit import feature
from scripts.experiments.study_cards.math_teacher.state_score import summary
from scripts.experiments.study_cards.math_teacher.mechanism import TRAIN,chosen,schedule,public
from scripts.experiments.study_cards.math_teacher.support import keyed,functional_source
from scripts.experiments.study_cards.math_teacher.choices import validate,candidates,contrast
from scripts.experiments.study_cards.math_teacher.experience import NOTE
from scripts.experiments.study_cards.math_teacher.deployment_score import compare,annotate,group
from scripts.experiments.study_cards.math_teacher.audit_steps import delta
from scripts.experiments.study_cards.math_teacher.sensitivity import measure,relax
from scripts.experiments.study_cards.math_state.panel import TOKENIZER,encode
from scripts.experiments.tutor_repair.task import rows,read

@pytest.fixture(scope="module")
def panel():
    return {r["i"]:r for r in rows(ROOT/"quote_panel02/rows.jsonl")}
@pytest.fixture(scope="module")
def tok():
    return Tokenizer.from_file(str(TOKENIZER))

def test_frozen_panel_and_public_only(panel,tok):
    records=keyed("quote_panel02")
    assert len(records)==58 and set(chosen())==set(TRAIN)
    assert len({m["id"] for m in panel.values()})==58
    assert sum(t["changed"] for t in panel.values())==34
    assert sum(t["reversible"] for t in panel.values())==50
    separated=[t for i,t in panel.items() if i not in TRAIN]
    assert sum(r["q"] in ("1101","2291") for r in separated)==6
    assert not any(r["q"]=="2291" for r in separated)
    for i,c in records.items():
        meta=panel[i]
        p=public(c["raw"],meta,tok)
        assert p["prompt"]==encode(tok,p["public"])
        assert not any(phrase in str(p["public"]) for phrase in ["备课检查","核过的旧题条件",*NOTE.values()])
        assert meta["excerpt"] in str(c["quote"]["public"])
        assert (c["guided"]["prompt"]!=c["donor"]["prompt"])==meta["changed"]
        assert set(p)=={"i","q","public","prompt","prediction"}

def test_real_roles_and_contrasts(panel,tok):
    # GPU helper uses the Transformers tokenizer API; base tokenizers returns an Encoding.
    class HFTokenView:
        def encode(self,s,add_special_tokens):
            return tok.encode(s,add_special_tokens=add_special_tokens).ids
        def decode(self,ids):
            return tok.decode(ids)
    validated=HFTokenView()
    validate()
    for item in panel.values():
        for pieces in candidates(item).values():
            t=contrast(validated,pieces)
            assert t["position"]==len(t["prefix"])+1
            assert t["right"]!=t["wrong"]

def test_deterministic_trajectories_and_rule(panel,tok):
    assert schedule(42,1,True)==[{"ids":[99,50],"seed":42}]
    for g in [1,2]:
        for k in [42,314]:
            src=schedule(k,g)
            assert src==schedule(k,g) and len(src)==6
            assert len(set(r["seed"] for r in src))==6
            assert Counter(i for t in src for i in t["ids"])==Counter({i:2 for i in TRAIN})
    notes=read(ROOT/"memory01/memory.json")
    assert notes["source"]=="verify_mech_gen1_02"
    base=keyed("quote_panel02")
    for i in TRAIN:
        msgs=base[i]["quote"]["public"]
        ids={}
        for key_,pattern in NOTE.items():
            q=[dict(x) for x in msgs]
            text=notes["texts"][key_][str(i)]
            assert text==(pattern if panel[i]["q"]=="1101" else "")
            q[-1]["content"]+="\n"+text
            ids[key_]=encode(tok,q)
        assert len(ids["updated"])==len(ids["sham"])
        assert (ids["updated"]!=ids["sham"])==(i in (231,99))
        assert ids["sham"]!=base[i]["quote"]["prompt"]

def test_identity_observes_only_cited_facts():
    assert key("1101","[1104]正确",{"1104":0})!=key("1101","[1104]正确",{"1104":1})
    assert key("1101","[1104]正确",{"1104":1,"0":0})==key("1101","[1104]正确",{"1104":1})
    assert key("1101","旧题",{"1":0})!=key("1101","旧题",{"1":1})
    assert key("1101","[1104]",{})!=key("1101","[1104]",{"1104":0})

def test_state_totals_not_success_leak():
    dim=dict(hist=slice(0,10),recent=slice(10,20),structure=slice(20,22),counts=slice(22,28),smooth=slice(28,52))
    z=np.zeros((2,52))
    z[:,10]=.6
    z[0,22:28]=[1,2,0,0,2,0]
    z[1,22:28]=[2,1,0,0,0,2]
    for i in range(2):
        for k,(r,f) in enumerate(z[i,22:28].reshape(3,2)):
            n=r+f
            z[i,28+k*8:36+k*8]=[(r+1)/(n+2),2/(n+2),float(n==0),n,n,0,1 if r else -1,1 if f else -1]
    f=feature(z,dim)
    assert np.array_equal(f[0,:-3],f[1,:-3])
    assert f[0,-2]==f[1,-2]==0 and f[0,-3]==pytest.approx(-.16)
    assert f[0,-1]>0>f[1,-1]

def test_within_learner_equal_weights_and_cell_match():
    def row(s,y,p,k):
        return dict(student=s,y=y,p=dict.fromkeys(("window","control","own","swap"),p),key=k,month=1)
    items=[row(1,1,.4,"a"),row(1,0,.2,"a"),row(1,0,.1,"b"),
           row(2,1,.3,"a"),row(2,0,.3,"b"),row(3,0,.45,"a")]
    s=summary(items)
    assert s["pairs"]==3 and s["eligible"]==2 and s["auc"]["own"]==.75
    m=summary(items,match=True)
    assert m["pairs"]==1 and m["eligible"]==1 and m["auc"]["own"]==1.

def test_eos_and_leakage_choices_are_narrow():
    f=dict(q="3817",ended=True,bits="111110",draft="减数缩小了10倍",why="明示减数缩小十倍")
    assert relax(f)=="reverse"
    assert relax(dict(f,ended=False)) is None
    assert relax(dict(f,draft=f["draft"]+"如120")) is None
    assert relax(dict(f,bits="011110")) is None

def test_direct_output_gradient_weighting():
    w=[3/26]*8+[1/26]*2
    u=dict(kl=[1.]*10,grad=w,weight=w,loss=1.,s_top=[0]*10,t_top=[1]*10)
    m=measure(u,9)
    assert m["current_grad8"]==pytest.approx(72/74)
    assert m["equal_grad8"]==pytest.approx(.8)
    assert m["equal_kl8"]==pytest.approx(.8)
    assert m["current_kl8"]==pytest.approx(24/26)
    assert m["after_first_top"]==1

def test_lora_product_norm_on_tiny_weights():
    rng=np.random.default_rng(42)
    a,b,a0,b0=[rng.normal(size=s).astype(np.float32) for s in [(2,4),(5,2)]*2]
    pair=lambda u,v:{"m.lora_A.weight":u,"m.lora_B.weight":v}
    diff=delta(pair(a,b),pair(a0,b0))
    truth=2*(b.astype(float)@a-b0.astype(float)@a0)
    assert diff["effective"]==pytest.approx(np.linalg.norm(truth))
    assert diff["products"]==1 and diff["tensors"]==2
    assert delta(pair(-a,-b),pair(a,b))["effective"]==pytest.approx(0,abs=1e-6)

def test_diagnosis_all_classes_and_invalid():
    v=diagnostics({0:LABELS[0],1:LABELS[1]},{0:LABELS[0],1:""})
    assert v["n"]==2 and v["macro_f1"]==.25 and v["accuracy"]==.5
    assert v["confusion"][1][-1]==1 and v["classes"][LABELS[3]]["recall"] is None
    assert v["api"]==0

def test_deployment_restores_denominators():
    def sample(i,body,bits):
        x=dict(content=body,ended=True,i=i,q="1101",results={"1104":1},anchor="1104",prediction="x",excerpt="原摘录",
               other_question=False,live3=False,pad=2,batch=0)
        paper=dict(draft=body,q=x["q"],visible=x["results"],bits=bits,action="conserve",ended=True)
        return annotate(x,paper)
    ok="111111"
    err="101111"
    x={i:sample(i,"[1104]",b) for i,b in enumerate((ok,err,ok,err))}
    y={i:sample(i,"[1104]",b) for i,b in enumerate((err,ok,ok,err))}
    res=compare(x,y)
    assert [res[t] for t in ("gain","loss","both","neither")]==[1]*4
    assert "same" in group(x[1])
    assert sample(8,"[2291]",err)["training_id_elsewhere"]==1
    with pytest.raises(AssertionError):
        compare(x,dict(list(y.items())[:3]))

def test_reused_functions_have_expected_scope():
    text,src=functional_source()
    assert len(src)==3 and "response[:-1]" in text and "teacher.detach()" in text
    assert "model.requires_grad_(False)" in text
    assert "model.set_adapter(\"default\")" in text

def test_readout_counts_distinct_people_with_identical_text():
    from scripts.experiments.study_cards.math_teacher.conservation import repeat_stats
    a=dict(i=4,q="1101",results={"1104":1},draft="32块")
    b=dict(a,i=7,results={"1104":0})
    c=dict(a,i=9,q="1102")
    assert repeat_stats([a,b,c])==dict(same_q=1,same_words=1,different_history=1,distinct=2,duplicates=1)
    with pytest.raises(AssertionError):
        repeat_stats([a,a])

def test_qualitative_total_handling_uses_one_blind_label_per_text(tmp_path):
    from scripts.experiments.study_cards.math_teacher.conservation import read_total
    path=tmp_path/"map.tsv"
    path.write_text("2 ask\n3 state\n",encoding="utf8")
    assert read_total(path,{2,3})=={2:"ask",3:"state"}
    for bad in ("2 ask\n2 ask\n3 none\n","2 none\n","2 ask\n3 skip\n"):
        path.write_text(bad,encoding="utf8")
        with pytest.raises(AssertionError):
            read_total(path,{2,3})

def test_local_reader_keeps_source_text_inert():
    from scripts.experiments.study_cards.math_teacher.view import embed
    obj={"note":"<script>&</script>\n提示", "results":[2189,770]}
    s=embed(obj)
    assert "<" not in s and "&" not in s
    assert json.loads(s)==obj

@pytest.mark.parametrize("wording",["之前的[770]你做对了","你之前做对了[770]"])
def test_deployment_prior_and_similarity_exception(tmp_path,monkeypatch,wording):
    import scripts.experiments.study_cards.math_teacher.adjudicate as mod
    from scripts.experiments.tutor_repair.task import add,write,digest
    monkeypatch.setattr(mod,"ROOT",tmp_path)
    monkeypatch.setattr(mod,"pin",lambda a,b:tmp_path/b)
    criteria=tmp_path/"读稿说明.md"
    criteria.write_text("本地",encoding="utf8")
    (tmp_path/"scores").write_text("data",encoding="utf8")
    write(tmp_path/"info.json",dict(policy=digest(criteria),source="blind",unread=2,reused=0))
    (tmp_path/"reuse.jsonl").touch()
    answers=[]
    for num,hit in [(1,0),(2,1)]:
        row=dict(num=num,q="3261",visible={"770":hit},draft=wording,ended=True)
        add(tmp_path/"paper.jsonl",row)
        add(tmp_path/"key.jsonl",dict(num=num,links=[dict(ended=True)],old=[]))
        answers.append(dict(**row,bits="111111" if hit else "110111",action="share"))
    monkeypatch.setattr(mod,"load_scores",lambda spec:answers)
    for valid in (True,False):
        folder=tmp_path/str(valid)
        folder.mkdir()
        if not valid:answers[0]["action"]="other"
        mod.run(folder,"review","scores")
        assert bool(read(folder/"opposite_reports.json"))==valid
        assert bool(read(folder/"check.json")["similar_diff"])!=valid

def test_visible_history_obeys_time_and_item_boundaries():
    from scripts.experiments.study_cards.math_teacher.readout_audit import history

    def entry(q,day,answer):
        return f"[{q}] 旧题 {q} 知识点: 加减 时间: 2021-05-0{day}T12:30:00 结果: {answer}"

    def parse(*items):
        current="[9] 现在有多少？ 知识点: 加减 时间: 2021-05-03T12:30:00\n"
        return history(current+"学情记录\n"+json.dumps({"可引用历史":list(items)},ensure_ascii=False))

    good,bad=entry(1,1,"正确"),entry(2,1,"错误")
    assert parse(good,bad)[:2]==("9",{"1":1,"2":0})
    invalid=[(),(good,good),(entry(9,1,"正确"),),(entry(3,3,"错误"),),
             (entry(3,4,"正确"),),(entry(4,2,"错误"),good),(entry(1,1,"未作答"),)]
    for records in invalid:
        with pytest.raises(AssertionError):
            parse(*records)

def test_capacity_does_not_pool_anchors_or_count_wrong_diagnosis_pairs():
    from scripts.experiments.study_cards.math_teacher.capacity import mark,plan
    assert mark(r"总数为20\square\div 5")==mark("总数为60")
    def s(i,kind,ok,a,b):
        return dict(i=i,prediction=kind,old=[dict(q="2",ok=ok,eligible=a),dict(q="11",ok=ok,eligible=b)])
    group=[s(1,"A",0,True,True),s(2,"A",1,True,True),
           s(3,"A",1,False,True),s(4,"B",0,True,True)]
    assert [x["h"] for x in plan(group,False,False)]==["2","11"]
    assert plan(group,True,False)[0]["h"]=="11"
    best=plan(group,True,True)[0]
    assert best==dict(h="2",n=1,pairs=[dict(no=1,yes=2,prediction="A")])
    assert plan(group[2:],True,True)==[]
