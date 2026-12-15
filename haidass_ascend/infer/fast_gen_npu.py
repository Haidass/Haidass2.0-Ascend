"""Haidass batched NPU inference, left-padded prefill and incremental KV/conv/N-gram state."""
import time,json,sys
from pathlib import Path
import torch,torch_npu
import torch.nn.functional as F
from core import TOKENIZER as tok,build,ids_for
from eval_v2 import evaluate,decode,dev
torch.npu.matmul.allow_hf32=False
def chat_ids(history):
    return ids_for(history)[0]+tok.encode('<|im_start|>assistant\n',add_special_tokens=False).ids
def pad(seqs):
    t=max(map(len,seqs))
    return torch.tensor([[36802]*(t-len(s))+s for s in seqs],dtype=torch.long)
def rms(x,mod):
    return torch_npu.npu_rms_norm(x.float(),mod.weight,mod.eps)[0]
class Engine:
    def __init__(self,path):
        model=build(ckpt=path).eval()
        ng=model.model.ngram
        self.lookup=type(ng)(model.config)
        for key,v in ng.named_buffers():setattr(self.lookup,key,v.clone())
        f=torch.arange(2048)[:,None]*model.model.rope_inv_freq('cpu')
        self.cs=torch.stack([f.cos(),f.sin()])
        self.m=model.model.to(dev)
        self.net=model
    def start(self,x):
        self.length=0
        self.cache=[None]*len(self.m.layers)
        self.segments=torch.empty((len(x),0),dtype=torch.long)
        self.tail=x[:,:0];self.bounds=self.tail.bool()
        self.v0=None
        return self.step(x)
    def step(self,x):
        # Only two token IDs and their start flags are needed for the new lookup.
        B,T=x.shape;prev=self.length;end=prev+T
        assert end<=2048 and (not prev or T==1)
        ids=torch.cat([self.tail,x],1)
        b=x==36802
        if not prev:
            b[:,0]=True;b[:,1:]|=(x[:,:-1]==36802)|(x[:,:-1]==0)
        else:b[:,0]|=(self.tail[:,-1]==36802)|(self.tail[:,-1]==0)
        bd=torch.cat([self.bounds,b],1)
        bi,tri=self.lookup.rows(ids,bd)
        gram=torch.where(tri!=0,tri,bi)[:,-T:].contiguous().to(dev)
        self.tail=ids[:,-2:].clone();self.bounds=bd[:,-2:].clone()
        seg=b.long().cumsum(1)
        if prev:
            seg+=self.segments[:,-1:];pos=torch.where(b,0,self.lastpos+1)
        else:
            p=torch.arange(T).expand_as(x);pos=p-torch.where(b,p,0).cummax(1).values
        self.lastpos=pos[:,-1:]
        self.segments=torch.cat([self.segments,seg],1)
        bad=(seg[:,:,None]!=self.segments[:,None,:])
        if not prev:bad|=torch.ones(T,T,dtype=torch.bool).triu(1)
        mask=bad[:,None].to(dev)
        cs=self.cs[:,pos].unsqueeze(-2).to(dev)
        cos,sin=cs.unbind()
        m1=(pos>=1).float().unsqueeze(-1).to(dev);m2=(pos>=2).float().unsqueeze(-1).to(dev)
        def rope(z):
            a,b=z[...,:32].chunk(2,-1)
            return torch.cat((a*cos-b*sin,a*sin+b*cos,z[...,32:]),-1)
        m=self.m
        h=m.embed_tokens(x.to(dev)).float()
        for i,blk in enumerate(m.layers):
            if i==2:h=h+F.linear(F.embedding(gram,m.ngram.table),m.ngram.proj).float()
            a=blk.self_attn;z=rms(h,blk.input_layernorm)
            raw=a.qkv_proj(z).float();w=a.canon
            prior=self.cache[i]
            hist=F.pad(raw,(0,0,2,0)) if prior is None else torch.cat([prior[2],raw],dim=1)
            combined=raw+raw*w[:,0]+hist[:,1:-1]*m1*w[:,1]+hist[:,:-2]*m2*w[:,2]
            q,k,v=combined.view(B,T,3,8,64).unbind(2)
            q=rope(rms(q.contiguous(),a.q_norm)).transpose(1,2)
            k=rope(rms(k.contiguous(),a.k_norm)).transpose(1,2)
            # Layer-zero values for earlier positions are already in each mixed V cache.
            if i==0:self.v0=v.contiguous()
            else:v=a.value_mix[0]*v+a.value_mix[1]*self.v0
            v=v.transpose(1,2)
            if prior is not None:
                k=torch.cat([prior[0],k],2);v=torch.cat([prior[1],v],2)
            self.cache[i]=(k,v,hist[:,-2:].clone())
            scores=(q@k.transpose(2,3))*.125
            prob=scores.float().masked_fill(mask,-float('inf')).softmax(-1)
            o=(prob@v).transpose(1,2)
            gate=a.w_gate(z).float().sigmoid().unsqueeze(-1)
            h=h+a.o_proj((o.float()*gate).reshape(B,T,512)).float()
            g=blk.mlp.gate_up_proj(rms(h,blk.post_attention_layernorm))
            h=h+blk.mlp.down_proj(torch_npu.npu_swiglu(g,dim=-1)).float()
        self.length=end
        return F.linear(rms(h[:,-1].contiguous(),m.norm),m.embed_tokens.weight).float()
    @torch.inference_mode()
    def chat(self,histories,cap):
        p=pad([chat_ids(h) for h in histories]);finished=torch.zeros(len(p),dtype=torch.bool)
        outputs=[];start=time.perf_counter()
        for t in range(cap):
            logits=self.start(p) if not t else self.step(nextid[:,None])
            nextid=logits.argmax(-1).cpu()
            outputs.append(nextid);finished|=(nextid==36801)|(nextid==0)
            if finished.all():break
            nextid=torch.where(finished,36802,nextid)
        result=decode(torch.stack(outputs,1).tolist(),tok,[36801,0])
        elapsed=time.perf_counter()-start
        count=sum(v['tokens']+int(v['eos']) for v in result)
        self.speed=dict(prompts=len(p),seconds=elapsed,generated=count,tokens_per_second=count/elapsed,decode_steps=len(outputs))
        print('GEN',self.speed,flush=True)
        return result
    @torch.inference_mode()
    def parity(self):
        prompts=[['My dog is Pip.','Got it.','What is his name?'],['Help me pack.','Where to?','Oslo in winter.'],['Write to Liz.','Hi Liz, lunch today?','Change today to Friday.'],['I like jazz.','Any favorite artists?','Give two names.']]
        x=pad([chat_ids(p) for p in prompts])
        ng=self.m.ngram;forward=ng.forward
        # Independent official full-sequence model. Only move exact integer lookup to CPU.
        def lookup(ids,boundary):
            bi,tri=self.lookup.rows(ids.cpu(),boundary.cpu())
            return F.linear(F.embedding(torch.where(tri!=0,tri,bi).to(dev),ng.table),ng.proj)
        ng.forward=lookup
        torch.npu.synchronize();start=time.perf_counter()
        errors=[];matches=[];trace=[]
        try:
            for t in range(8):
                fast=self.start(x) if not t else self.step(x[:,-1:])
                ref=self.net(input_ids=x.to(dev),attention_mask=(x!=36802).long().to(dev),use_cache=False,logits_to_keep=1).logits[:,0]
                errors.append((fast-ref).abs().max().item())
                token=ref.argmax(-1).cpu();matches.append((fast.argmax(-1).cpu()==token).sum().item())
                trace.append(token.tolist());x=torch.cat((x,token[:,None]),1)
        finally:ng.forward=forward
        res=dict(prompts=4,greedy_steps=8,matched=sum(matches),total=32,max_logit_diff=max(errors),seconds=time.perf_counter()-start,errors=errors,tokens=trace)
        print('parity',res,flush=True);Path('docs/kv_parity.json').write_text(json.dumps(res,indent=2))
        assert sum(matches)==32 or max(errors)<.03
if __name__=='__main__':
    name=sys.argv[1] if len(sys.argv)>1 else 'sft0'
    eng=Engine(sys.argv[2] if len(sys.argv)>2 else 'runs/v2-sft0/final/model.safetensors')
    if name=='sft0':eng.parity()
    evaluate(eng,name)

