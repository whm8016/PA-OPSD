from .pack import *
def run(o):
    o.mkdir()
    src=o.parent/'fit02_in';m=read(src/'manifest.json')
    for k,v in m['files'].items():
        assert digest(src/k)==v
        shutil.copyfile(src/k,o/k)
    write(o/'manifest.json',dict(m,stage=o.name.removesuffix('_in'),replay_of=digest(src/'manifest.json'),
             code={'worker.py':digest(HERE/'calibrate.py')}))
if __name__=='__main__':run(Path(sys.argv[1]))
