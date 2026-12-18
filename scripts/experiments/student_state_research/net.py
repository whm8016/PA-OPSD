"""Batch-time adaptation of context-aware monotone attention for the LongTutor replay."""
from common import *
from sequence_data import WIDTH as D,th
from torch import nn
from torch.nn import functional as F
import math
class DecayAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Linear(D,D,bias=False)
        self.value=nn.Linear(D,D)
        self.output=nn.Linear(D,D,bias=False)
        self.decay=nn.Parameter(th.full((1,2,1,1),-1.2))
    def forward(self,x,keys,values,query_idx,include):
        def heads(z):
            return z.reshape(z.shape[0],z.shape[1],2,D//2).transpose(1,2)
        h=heads(self.embed(x));k=heads(self.embed(keys));v=heads(self.value(values))
        s=(h@k.transpose(-1,-2))/math.sqrt(D//2)
        axis=th.arange(keys.shape[1])
        delta=query_idx[:,None,:,None]-axis
        keep=(axis>0)&(delta>=0 if include else delta>0)
        with th.no_grad():
            raw=s.masked_fill(~keep,-1.e8).softmax(-1)*keep
            # Within-batch entries are already averaged. Gap is in timestamp batches.
            # A sum minus a prefix may leave 1e-7 on the last visible key.
            # sqrt would amplify it; an exclusive suffix has an exact zero.
            later=F.pad(raw[...,1:].flip(-1).cumsum(-1).flip(-1),(0,1))
            length=(later*delta.clamp_min(0)).clamp_min(0).sqrt()
        attenuation=th.exp(-F.softplus(self.decay)*length).clamp_min(1e-5)
        a=(s*attenuation).masked_fill(~keep,-1.e8).softmax(-1)*keep
        z=(a@v).transpose(1,2).reshape(x.shape)
        return self.output(z)
class Recall(nn.Module):
    def __init__(self,kind,sizes,numeric):
        super().__init__()
        self.kind=kind
        self.paths=nn.Embedding(sizes[0],D,padding_idx=0)
        self.slope=nn.Embedding(sizes[0],D,padding_idx=0)
        self.math=nn.Embedding(sizes[1],D,padding_idx=0)
        self.semantics=nn.Linear(32,D,bias=False)
        self.obs=nn.Sequential(nn.Linear(2*D+2,D),nn.Tanh())
        self.gru=nn.GRU(D,D,batch_first=True)
        self.q_self=DecayAttention()
        self.y_self=DecayAttention()
        self.lookup=DecayAttention()
        self.norm1=nn.LayerNorm(D)
        self.norm2=nn.LayerNorm(D)
        self.norm3=nn.LayerNorm(D)
        self.reader=nn.Sequential(nn.Linear(2*D+numeric,32),nn.GELU(),nn.Linear(32,1))
        with th.no_grad():
            for module in [self.paths,self.slope,self.math]:
                module.weight.mul_(.18);module.weight[0].zero_()
    @staticmethod
    def avg(table,codes):
        return table(codes).sum(-2)/codes.ne(0).sum(-1,keepdim=True).clamp_min(1)
    def forward(self,x,maps,rot=False):
        q=x['query'];pos=x['token']
        z=maps[0][q]
        a=self.avg(self.paths,z)+.15*x['offset'].unsqueeze(-1)*self.avg(self.slope,z)
        if self.kind in ('math','fusion'):a=a+self.avg(self.math,maps[1][q])
        if self.kind in ('semantic','fusion'):a=a+.18*self.semantics(maps[2][q])
        static=self.norm1(a)
        if self.kind=='plain':return static,th.zeros_like(static)
        n=x['idx'].shape[0];steps=int(pos.max())+1
        def pool(t):
            ret=t.new_zeros((n,steps,D),dtype=th.float64)
            padded=x['inv'].unsqueeze(-1).double()*t.double()
            return ret.scatter_add_(1,pos.unsqueeze(-1).expand(-1,-1,D),padded).to(t.dtype)
        truth=x['rotate' if rot else 'grade'].float()
        diff=truth-th.sigmoid(x['offset'])
        g=self.obs(th.cat([static,static*diff.unsqueeze(-1),truth.unsqueeze(-1),diff.unsqueeze(-1)],dim=-1))
        memory=pool(g)
        if self.kind=='gru':
            # The first token has no previous hidden state.
            seq=self.gru(memory[:,1:])[0]
            seq=th.cat((th.zeros_like(memory[:,:1]),seq),dim=1)
            ctx=th.gather(seq,1,(pos-1).clamp_min(0).unsqueeze(-1).expand(-1,-1,D))
        else:
            seq=th.arange(steps).expand(n,steps)
            m=self.norm2(memory+self.y_self(memory,memory,memory,seq,True))
            k=pool(static)
            history=self.norm3(k+self.q_self(k,k,k,seq,True))
            request=self.norm3(static+self.q_self(static,k,k,pos,False))
            ctx=self.lookup(request,history,m,pos,False)
        return static,ctx
    def predict(self,x,static,ctx):
        return x['offset']+self.reader(th.cat([static,ctx,x['dense']],dim=-1)).squeeze(-1)
