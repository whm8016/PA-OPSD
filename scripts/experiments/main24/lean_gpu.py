"""Limit CUDA cache residency between phases. No changes to logits or optimizer math."""
import json
import torch


def trim(out, scope):
    assert not torch.cuda.is_current_stream_capturing()
    before=torch.cuda.memory_reserved()
    if before-torch.cuda.memory_allocated() > 32*2**20:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    if scope:
        m=torch.cuda.memory_stats()
        record=dict(phase=scope,previous=before,allocated=torch.cuda.memory_allocated(),
                    reserved=torch.cuda.memory_reserved(),free=torch.cuda.mem_get_info()[0],
                    split=m["inactive_split_bytes.all.current"],peak=torch.cuda.max_memory_allocated())
        with (out/"residency.jsonl").open("a",encoding="utf8") as fp:
            print(json.dumps(record),file=fp)


def install(net,base,out):
    """Release unused prefill buffers before single-token decoding on this device."""
    orig=net.generate
    def generate(ids,**kw):
        trim(out,"start")
        seen=[]
        def after(module,inputs,output):
            if not seen:
                seen.append(True)
                trim(out,"prefill")
        hook=base.register_forward_hook(after)
        try:
            seq=orig(ids,**kw)
            assert seen
        finally:
            hook.remove()
        trim(out,"decode")
        return seq
    net.generate=generate
    # The outer PEFT forward is called once per pass, not per decoder layer.
    net.register_forward_pre_hook(lambda m,args:trim(out,None))
    trim(out,"load")


def attach(opt, out):
    """Keep the two unused Adam tensors in host memory between optimizer calls.

    Their original FP32 bytes go back to CUDA before each AdamW update. The step
    counters stay where AdamW created them. LoRA tensors and gradients never move.
    """
    def copy_moments(opt, to_cuda):
        params=opt.param_groups[0]["params"]
        assert len(params)==392
        if not opt.state:
            assert to_cuda
            return
        assert len(opt.state)==len(params)
        moved=0
        for p in params:
            assert p.is_cuda and p.requires_grad
            state=opt.state[p]
            assert set(state)=={"exp_avg","exp_avg_sq","step"}
            for k in ("exp_avg","exp_avg_sq"):
                a=state[k]
                assert a.is_cuda!=to_cuda and a.shape==p.shape and a.dtype==p.dtype==torch.float32
                state[k]=a.to(device=p.device if to_cuda else "cpu")
                moved+=a.numel()
        assert moved==40370176
    def before(optimizer,args,kwargs):
        trim(out,None)
        copy_moments(optimizer, True)
    def after(optimizer,args,kwargs):
        copy_moments(optimizer,False)
        trim(out,"adam")
    opt.register_step_pre_hook(before)
    opt.register_step_post_hook(after)
