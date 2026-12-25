"""Local-only hardware checks shared by the frozen probe and real updates."""
import hashlib
import json
from pathlib import Path


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def stat(path):
    t=path.stat()
    return [t.st_dev,t.st_ino,t.st_size,t.st_mtime_ns,t.st_ctime_ns]


def verify_base(path,cfg,out):
    assert cfg["stamps"]=={k:stat(path/k) for k in cfg["base_files"]}
    cache=cfg["cache"]
    if cache:
        proof=Path.cwd().parents[3]/cache["path"]
        assert proof.is_file() and sha(proof)==cache["digest"]
        prior=json.loads(proof.read_text("utf8"))
        assert prior["full"] and prior["stamps"]==cfg["stamps"] and prior["path"]==str(path)
        base=prior["sha"]
    else:
        base={}
        for k in cfg["base_files"]:
            base[k]=sha(path/k)
            print("model file",k,base[k]==cfg["base_files"][k],flush=True)
    assert base==cfg["base_files"] and cfg["stamps"]=={k:stat(path/k) for k in base}
    (out/"base.json").write_text(json.dumps(dict(sha=base,full=not cache,stamps=cfg["stamps"],
        path=str(path),cache=cache)),encoding="utf8")


def release_embedding(base,net,torch,cfg,out):
    """Only the frozen input lookup moves to the host. All logits and adapters remain on CUDA."""
    layer=base.get_input_embeddings()
    assert not layer.weight.requires_grad and layer.weight.dtype==torch.bfloat16
    assert layer.weight.data_ptr()!=base.get_output_embeddings().weight.data_ptr()
    indices=torch.tensor([[0,1,123,24567,151643,151645,151001]],device="cuda")
    with torch.no_grad():
        old=layer(indices)
        layer.to(device="cpu")
        assert not layer.weight.is_cuda
        def embedding(ids):
            assert ids.device.type=="cuda" and not layer.weight.requires_grad
            return torch.nn.functional.embedding(ids.cpu(),layer.weight).to(ids.device)
        layer.forward=embedding
        # The archived model chooses its input device from the first parameter.
        # A frozen, zero-size CUDA marker keeps that choice independent of layer storage.
        base.register_parameter("_cuda_input",torch.nn.Parameter(torch.empty(0,device="cuda"),requires_grad=False))
        assert next(net.parameters()).is_cuda and base.device.type=="cuda"
        assert torch.equal(layer(indices),old) and layer.weight.grad is None
        assert all(t.is_cuda or t is layer.weight for t in net.parameters())
    del old
    torch.cuda.empty_cache()
    (out/"embedding.json").write_text(json.dumps(dict(equal=True,frozen=True,dtype=str(layer.weight.dtype),
        size=list(layer.weight.shape),indices=indices.tolist(),device=str(layer.weight.device),
        activation="cuda",after=torch.cuda.mem_get_info(),torch=torch.__version__)),encoding="utf8")
