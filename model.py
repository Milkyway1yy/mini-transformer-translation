"""Explicit attention/encoder/decoder implementation for educational translation."""
import math
import torch
from torch import nn

class Attention(nn.Module):
    def __init__(self,d,heads):
        super().__init__();assert d%heads==0
        self.heads=heads;self.q=nn.Linear(d,d);self.k=nn.Linear(d,d);self.v=nn.Linear(d,d);self.out=nn.Linear(d,d)
    def forward(self,q,k,v,mask=None):
        b,t,d=q.shape
        def split(x):return x.reshape(b,-1,self.heads,d//self.heads).transpose(1,2)
        q,k,v=split(self.q(q)),split(self.k(k)),split(self.v(v));scores=q@k.transpose(-1,-2)/math.sqrt(d//self.heads)
        if mask is not None:scores=scores.masked_fill(mask,float('-inf'))
        return self.out((scores.softmax(-1)@v).transpose(1,2).reshape(b,t,d))

class Block(nn.Module):
    def __init__(self,d,heads,decoder=False):
        super().__init__();self.attn=Attention(d,heads);self.cross=Attention(d,heads) if decoder else None
        self.norms=nn.ModuleList([nn.LayerNorm(d) for _ in range(3)])
        self.ff=nn.Sequential(nn.Linear(d,4*d),nn.ReLU(),nn.Linear(4*d,d))
    def forward(self,x,mask,memory=None,srcmask=None):
        y=self.norms[0](x);x=x+self.attn(y,y,y,mask)
        if self.cross is not None:x=x+self.cross(self.norms[1](x),memory,memory,srcmask)
        return x+self.ff(self.norms[2](x))

class Transformer(nn.Module):
    def __init__(self,src_vocab,tgt_vocab,d=48,heads=4,layers=2):
        super().__init__();self.d=d;self.src=nn.Embedding(src_vocab,d,padding_idx=0);self.tgt=nn.Embedding(tgt_vocab,d,padding_idx=0)
        self.encoder=nn.ModuleList([Block(d,heads) for _ in range(layers)]);self.decoder=nn.ModuleList([Block(d,heads,True) for _ in range(layers)]);self.out=nn.Linear(d,tgt_vocab)
    def embed(self,x,table):
        pos=torch.arange(x.shape[1],device=x.device)[:,None];freq=torch.exp(torch.arange(0,self.d,2,device=x.device)*(-math.log(10000)/self.d))
        pe=torch.zeros(x.shape[1],self.d,device=x.device);pe[:,0::2]=torch.sin(pos*freq);pe[:,1::2]=torch.cos(pos*freq)
        return table(x)*math.sqrt(self.d)+pe
    def forward(self,src,tgt):
        sm=src.eq(0)[:,None,None,:];t=tgt.shape[1]
        tm=torch.triu(torch.ones(t,t,device=tgt.device,dtype=torch.bool),1)[None,None]|tgt.eq(0)[:,None,None,:]
        memory=self.embed(src,self.src)
        for block in self.encoder:memory=block(memory,sm)
        x=self.embed(tgt,self.tgt)
        for block in self.decoder:x=block(x,tm,memory,sm)
        return self.out(x)
