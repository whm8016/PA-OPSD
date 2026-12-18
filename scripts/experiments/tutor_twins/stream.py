"""Read-only bounded staging of verified BF16 tensors. No writable mmap on Windows."""
import struct,json,math
from pathlib import Path
class Shard:
    def __init__(self,path,framework,device='cpu'):
        self.path=Path(path)
        assert framework=='pt' and self.path.name.startswith('model-000')
        self.device=device
        with self.path.open('rb') as f:
            length,=struct.unpack('<Q',f.read(8))
            assert 1<=length<1024**2
            self.header=json.loads(f.read(length));self.start=f.tell()
        self.meta=self.header.pop('__metadata__')
        assert self.meta=={'format':'pt'}
        pos=0
        for v in sorted(self.header.values(),key=lambda x:x['data_offsets'][0]):
            assert v['dtype']=='BF16'
            lo,hi=v['data_offsets']
            assert lo==pos and hi-lo==2*math.prod(v['shape'])
            pos=hi
        assert pos+self.start==self.path.stat().st_size
    def metadata(self):return self.meta
    def keys(self):return list(self.header)
    def get_slice(self,k):return Part(self,k)
    def get_tensor(self,k):return self.get_slice(k)[...]
    def __enter__(self):return self
    def __exit__(self,*args):pass
class Part:
    def __init__(self,file,k):
        self.file=file;self.info=file.header[k]
    def get_shape(self):return self.info['shape']
    def get_dtype(self):return self.info['dtype']
    def __getitem__(self,idx):
        import torch
        assert idx is Ellipsis
        lo,hi=self.info['data_offsets']
        n=hi-lo
        out=torch.empty(n//2,dtype=torch.bfloat16,device=self.file.device)
        buf=bytearray(min(8*1024**2,n))
        with self.file.path.open('rb',buffering=0) as f:
            f.seek(self.file.start+lo)
            for i in range(0,n,len(buf)):
                size=min(len(buf),n-i)
                assert f.readinto(memoryview(buf)[:size])==size
                out[i//2:(i+size)//2].copy_(torch.frombuffer(buf,dtype=torch.bfloat16,count=size//2),non_blocking=False)
        return out.view(self.get_shape())
