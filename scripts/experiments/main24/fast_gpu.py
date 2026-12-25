"""One frozen student, three prompt policies, with non-triggered exact reuse."""
from boot import tr, warm, parent, start, net, tok, params, read, out, cfg, root, time, json, torch, peft, sha


@torch.inference_mode()
def generate():
    assert not cfg["train"] and cfg["key"]=="fast"
    torch.use_deterministic_algorithms(True)
    source=root/cfg["model"]
    assert source.resolve().is_relative_to(root/"outputs/pa_opsd/main24_20261221_r1")
    assert sha(source/"adapter_model.safetensors")==cfg["weights"]
    assert sha(source/"adapter_config.json")==cfg["config"]
    init=warm.weights(source)
    peft.set_peft_model_state_dict(net,init,adapter_name="default")
    net.eval()

    def check():
        assert net.active_adapter=="default" and not net.training
        active={n.replace(".default.","."):t for n,t in net.named_parameters() if t.requires_grad}
        assert len(params)==len(active)==len(init)==392 and init.keys()==active.keys()
        assert all(torch.equal(active[k].cpu(),v) for k,v in init.items())
        assert all(t.grad is None for t in net.parameters())
        warm.audit(net,parent,initial=False)

    check()
    inputs=read("inputs")
    assert len(inputs)==(4 if cfg["smoke"] else 128)
    commands=("public","general","lesson")
    result={name:{} for name in commands}
    count=0
    for active in [True,False]:
        cohort=[v for v in inputs if v["active"]==active]
        for offset in range(0,len(cohort),4):
            batch=cohort[offset:offset+4]
            for key in commands if active else ["public"]:
                prompts=[tr.op.ids(tok,v["prompts"][key]) for v in batch]
                assert max(map(len,prompts))+192<=32768
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    sequences=tr.generate(net,prompts,tok)
                for v,p,s in zip(batch,prompts,sequences,strict=True):
                    row=dict(i=v["i"],id=v["id"],prompt=p,tokens=s,active=active,
                             content=tok.decode(s,skip_special_tokens=True))
                    for arm in ([key] if active else commands):
                        assert row["i"] not in result[arm]
                        result[arm][row["i"]]=row
                    tr.append(out/"generated.jsonl",dict(row,arm=key))
                count+=len(batch)
                print(active,key,count,round(time.time()-start,1),torch.cuda.mem_get_info(),flush=True)
    check()
    for label,res in result.items():
        assert len(inputs)==len(res)
        for item in inputs:
            tr.append(out/(label+".jsonl"),res[item["i"]])
    (out/"done.json").write_text(json.dumps(dict(n=len(inputs),model=cfg["weights"],steps=0,actual=count,
        gradients=0,unchanged=True,deterministic=torch.are_deterministic_algorithms_enabled(),
        peak=torch.cuda.max_memory_allocated(),seconds=time.time()-start),allow_nan=False))


generate()
