from .dispatch import *
def main(out,port,name):
    root,uuid=init(out,port)
    ssh,_=gpu.transit(port)
    report=ssh(f"""set -eu
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "{uuid}"
cd {gpu.FOLDER}/{name}
echo '{sha(root/name/"input.tgz")}  input.tgz' | sha256sum -c -
tail -n 16 job.log
if test -f exitcode; then cat exitcode; else echo pending; fi""")
    print(report,flush=True)
    res=gpu.poll(port,name)
    dump(out/'received.json',dict(job=name,files={p.name:sha(p) for p in res.glob('*') if p.is_file()}))
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
