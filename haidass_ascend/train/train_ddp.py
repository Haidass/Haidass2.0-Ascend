"""Haidass DDP. All packed documents have their own N-grams, convolution, RoPE and causal attention."""
import argparse, math, json, os, time, datetime, random
from pathlib import Path
import numpy as np
import torch, torch_npu
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import save_file
from core import build, Fast, ids_for, cpu_batch, prepare, to_device

def dump(p,o):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(o,indent=2))
    tmp.replace(p)

class Packed(torch.nn.Module):
    def __init__(self,model,device):
        super().__init__()
        self.model=model
        self.device=device
        ng=model.model.ngram
        object.__setattr__(self,'rows',type(ng)(model.config))
        # Keep CPU lookup buffers off the HCCL path. Freeze the exact English table.
        for k,v in ng.named_buffers():
            setattr(self.rows,k,v.detach().cpu().clone())
        model.model.ngram.table.requires_grad_(False)
        freq=torch.arange(2048)[:,None]*model.model.rope_inv_freq('cpu')
        self.cs=torch.stack([freq.cos(),freq.sin()])
        self.mask=torch.ones(2048,2048,dtype=torch.bool).triu(1).to(device)
        self.model.to(device)
    def batch(self,x,y,b):
        assert b[:,0].all() and (y[b]==-100).all()
        pos=torch.arange(x.size(1))[None,:].expand_as(x)
        pos=pos-torch.where(b,pos,0).cummax(1).values
        ends=tuple(b.flatten().nonzero().flatten().tolist()[1:]+[x.numel()])
        bi,tri=self.rows.rows(x,b)
        gram=torch.where(tri!=0,tri,bi)
        shifted=F.pad(y[:,1:],(0,1),value=-100)
        take=(shifted.flatten()!=-100).nonzero().flatten()
        target=shifted.flatten().index_select(0,take)
        pad=(-len(take))%128 if len(take) else 128
        def dev(t):return t.contiguous().to(self.device,non_blocking=True)
        return (dev(x),dev(gram),dev(F.pad(take,(0,pad))),dev(F.pad(target,(0,pad),value=-100)),
                dev(self.cs[:,pos].unsqueeze(-2)),dev((pos>=1).float().unsqueeze(-1)),
                dev((pos>=2).float().unsqueeze(-1)),ends)
    def forward(self,batch):
        x,gram,take,target,cs,m1,m2,ends=batch
        B,T=x.shape
        m=self.model.model
        cos,sin=cs.unbind(0)
        def rms(z,mod):
            return torch_npu.npu_rms_norm(z.float(),mod.weight,mod.eps)[0]
        def rope(z):
            a,b=z[...,:32].chunk(2,-1)
            return torch.cat((a*cos-b*sin,a*sin+b*cos,z[...,32:]),-1)
        h=m.embed_tokens(x).float()
        for i,blk in enumerate(m.layers):
            if i==2:
                ng=m.ngram
                h=h+F.linear(F.embedding(gram,ng.table),ng.proj).float()
            a=blk.self_attn
            z=rms(h,blk.input_layernorm)
            raw=a.qkv_proj(z).float()
            w=a.canon
            pad=F.pad(raw,(0,0,2,0))
            qkv=raw+raw*w[:,0]+(pad[:,1:-1]*m1)*w[:,1]+(pad[:,:-2]*m2)*w[:,2]
            q,k,v=qkv.view(B,T,3,8,64).unbind(2)
            q=rope(rms(q.contiguous(),a.q_norm))
            k=rope(rms(k.contiguous(),a.k_norm))
            if i==0:v0=v
            else:v=a.value_mix[0]*v+a.value_mix[1]*v0
            q,k,v=(u.bfloat16().contiguous().view(-1,8,64) for u in (q,k,v))
            o=torch_npu.npu_fusion_attention(q,k,v,8,'TND',atten_mask=self.mask,scale=.125,
                 keep_prob=1.,sparse_mode=2,actual_seq_qlen=ends,actual_seq_kvlen=ends)[0]
            gate=a.w_gate(z).float().sigmoid().unsqueeze(-1)
            h=h+a.o_proj((o.view(B,T,8,64).float()*gate).reshape(B,T,512)).float()
            g=blk.mlp.gate_up_proj(rms(h,blk.post_attention_layernorm))
            h=h+blk.mlp.down_proj(torch_npu.npu_swiglu(g,dim=-1)).float()
        h=rms(h.flatten(0,1).index_select(0,take),m.norm)
        return F.cross_entropy(F.linear(h,m.embed_tokens.weight).float(),target,ignore_index=-100,reduction='sum')

def parity(model,path,dev):
    docs=[ids_for(d) for d in (
        ['I never finish a book. What can I try?', 'Pick a short one and read five pages after breakfast.',
         'What if I miss a day?', 'Just open it again the next morning.'],
        ['How can I keep basil fresh?', 'Trim the stems, then stand them in a jar of water on the counter.'],
        ['Write a friendly note to a neighbor about the music.', 'Hey! Would you mind turning the music down a bit after ten? Thanks for understanding.'])]
    ref=Fast(model,dev)
    ids,labels=cpu_batch(docs,128)
    lookup=type('Lookup',(),{'model':type('Base',(),{'ngram':path.rows})})
    unpacked=prepare((ids,labels),lookup)
    r=to_device(unpacked,dev)
    x=torch.full((1,2048),36802,dtype=torch.long);y=torch.full_like(x,-100);b=torch.zeros_like(x,dtype=torch.bool)
    end=0
    for tokens,lab in docs:
        n=len(tokens);b[0,end]=True;x[0,end:end+n]=torch.tensor(tokens);y[0,end:end+n]=torch.tensor(lab);end+=n
    b[0,end]=True
    packed=path.batch(x,y,b)
    assert torch.equal(packed[1].cpu()[0,:end],torch.cat([g[:len(d[0])] for g,d in zip(unpacked[2],docs)]))
    torch.npu.synchronize();begin=time.perf_counter()
    with torch.autocast('npu',dtype=torch.bfloat16):
        a=ref(r)
    a.backward()
    old=[p.grad.detach() for p in model.parameters() if p.requires_grad]
    model.zero_grad(set_to_none=True)
    with torch.autocast('npu',dtype=torch.bfloat16):
        z=path(packed)/int((labels!=-100).sum())
    z.backward()
    new=[p.grad.detach() for p in model.parameters() if p.requires_grad]
    def norm2(xs):return torch.stack([x.square().sum() for x in xs]).sum()
    base=norm2(old)
    delta=norm2((u-v for u,v in zip(old,new)))
    cosine=(base+norm2(new)-delta)/(2*(base*norm2(new)).sqrt())
    rel=(delta/base).sqrt().item()
    out=dict(reference_loss=a.item(),packed_loss=z.item(),grad_relative_l2=rel,grad_cosine=cosine.item(),
             seconds=time.perf_counter()-begin,docs=len(docs),parameters=sum(t.numel() for t in old),ngram_equal=True)
    out['passed']=abs(out['reference_loss']-out['packed_loss'])<.015 and rel<.05 and out['grad_cosine']>.998
    print(out,flush=True);dump(Path('docs/parity.json'),out)
    assert out['passed'],out

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['parity','bench','train'])
    parser.add_argument('--micro',type=int,default=4)
    parser.add_argument('--seconds',type=int,default=120)
    parser.add_argument('--lr',type=float,default=2e-5)
    parser.add_argument('--save',type=int,default=250)
    parser.add_argument('--ngram-lr-scale',type=float,choices=[0.,.1],default=0.)
    args=parser.parse_args()
    rank=int(os.getenv('LOCAL_RANK','0'));world=int(os.getenv('WORLD_SIZE','1'))
    torch.set_num_threads(3)
    dev='npu:'+str(rank)
    torch.npu.set_device(dev)
    model=build()
    path=Packed(model,dev)
    if args.ngram_lr_scale:
        assert args.mode=='train' and os.environ['JOB']=='v2-sft0-lr8e5-ngunfreeze'
        model.model.ngram.table.requires_grad_(True)
    if args.mode=='parity':return parity(model,path,dev)
    train(args,rank,world,model,path,dev)

def corpus():
    root=Path('data/en_sft0')
    info=json.loads((root/'manifest.json').read_text())
    assert info['language']=='en'
    shape=(info['stats']['packs'],2048)
    x=np.empty(shape,np.uint16);y=np.empty(shape,np.int32);b=np.empty(shape,bool)
    start=0
    for part in info['shards']:
        end=start+part['rows']
        with np.load(root/part['file']) as z:
            x[start:end]=z['input_ids'];y[start:end]=z['labels'];b[start:end]=z['boundary']
        start=end
    assert end==len(x)
    targets=(y!=-100).sum(1);useful=(x!=36802).sum(1)
    assert int(targets.sum())==info['stats']['assistant_tokens'] and int(useful.sum())==info['stats']['tokens']
    return x,y,b,targets,useful

def checkpoint(model,run,step,cfg):
    state={k:v.detach().contiguous().cpu() for k,v in model.state_dict().items() if k!='lm_head.weight'}
    assert state['model.ngram.table'].shape==(234376,64)
    name=run/f'step-{step:06d}.safetensors'
    assert not name.exists()
    save_file(state,str(name)+'.part',metadata={'format':'pt','step':str(step),'tied':'lm_head.weight=model.embed_tokens.weight'})
    Path(str(name)+'.part').replace(name)
    dump(run/'latest.json',dict(step=step,model=str(name),**cfg))

def train(args,rank,world,model,path,dev):
    bench=args.mode=='bench';run=Path('runs')/os.environ['JOB']
    assert json.load(open('docs/parity.json'))['passed']
    def log(*m):
        if rank==0:print(*m,flush=True)
    dist.init_process_group('hccl',timeout=datetime.timedelta(seconds=240))
    net=torch.nn.parallel.DistributedDataParallel(path,device_ids=[rank],broadcast_buffers=False,
          gradient_as_bucket_view=True,bucket_cap_mb=48)
    params=[p for p in model.parameters() if p.requires_grad]
    emb=model.model.embed_tokens.weight
    table=model.model.ngram.table
    groups=[dict(params=[p for p in params if p.ndim>=2 and p is not emb and p is not table],weight_decay=.05),
            dict(params=[p for p in params if p.ndim<2 or p is emb],weight_decay=0.)]
    if table.requires_grad:
        groups.append(dict(params=[table],weight_decay=0.,lr_scale=args.ngram_lr_scale))
    assert sum(len(g['params']) for g in groups)==len(params)
    opt=torch.optim.AdamW(groups,lr=args.lr,betas=(.9,.95),eps=1e-8,fused=True)
    x,y,b,targets,useful=corpus()
    batch=world*args.micro
    steps=math.ceil(len(x)/batch);warmup=max(1,round(steps*.04))
    order=np.random.default_rng(1215).permutation(len(x))
    # Fill the last group with zero-weight packs so every real row contributes exactly once.
    order=np.pad(order,(0,steps*batch-len(x)),constant_values=-1).reshape(steps,batch)
    cfg=dict(args=vars(args),world=world,steps=steps,warmup=warmup,table_frozen=not table.requires_grad,seed=1215)
    if not rank:
        if not bench:(run/'started').touch(exist_ok=False)
        dump(run/'config.json',cfg)
    log(cfg)
    dist.barrier();torch.npu.synchronize()
    def sync_time():
        torch.npu.synchronize();dist.barrier();torch.npu.synchronize()
        return time.perf_counter()
    start=sync_time();n_tokens=n_targets=0;window=start;window_tokens=0
    warm=8 if bench else 0
    for i,idx in enumerate(order):
        if i==warm:
            start=sync_time();wall=time.time();window=start;window_tokens=0
            if bench and rank==0:(run/'timing').touch()
        valid=idx[idx>=0];weight=int(targets[valid].sum());seen=int(useful[valid].sum())
        local=idx.reshape(world,args.micro)[rank]
        lx=x[local];ly=y[local];lb=b[local]
        if local.min()<0:ly[local<0]=-100
        inputs=path.batch(torch.from_numpy(lx.astype(np.int64)),torch.from_numpy(ly.astype(np.int64)),torch.from_numpy(lb))
        lr=args.lr if bench else args.lr*min((i+1)/warmup,1.)*(.55+.45*math.cos(math.pi*max(0,i+1-warmup)/(steps-warmup)))
        for g in opt.param_groups:g['lr']=lr*g.get('lr_scale',1.)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('npu',dtype=torch.bfloat16):
            loss=net(inputs)*(world/weight)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,foreach=True)
        val=loss.detach().clone()
        dist.all_reduce(val)
        value=val.item()/world;gn=norm.item()
        if not math.isfinite(value+gn):raise ArithmeticError((i,value,gn))
        opt.step()
        if i>=warm:n_tokens+=seen;n_targets+=weight
        window_tokens+=seen
        if i<3 or (i+1)%20==0 or i+1==steps:
            torch.npu.synchronize();now=time.perf_counter()
            log(f'step={i+1}/{steps} loss={value:.6f} grad_norm={gn:.5f} lr={lr:.4g} table_lr={lr*args.ngram_lr_scale:.4g} tok/s={window_tokens/(now-window):.1f} tokens={n_tokens}')
            window=now;window_tokens=0
        if bench and i>=warm and (i+1)%10==0:
            stop=torch.tensor([int(rank==0 and time.perf_counter()-start>=args.seconds)],device=dev,dtype=torch.int32)
            dist.broadcast(stop,src=0)
            if stop.item():break
        if not bench and ((i+1)%args.save==0 or i+1==steps):
            if rank==0:checkpoint(model,run,i+1,cfg)
            dist.barrier()
    elapsed=sync_time()-start
    summary=dict(dies=world,steps=i+1-warm,warmup_steps=warm,seconds=elapsed,start_unix=wall,end_unix=time.time(),
        tokens=n_tokens,assistant_tokens=n_targets,tokens_per_second=n_tokens/elapsed,assistant_tokens_per_second=n_targets/elapsed,
        peak_gib=torch.npu.max_memory_allocated()/2**30,micro=args.micro,sequence_length=2048,last_loss=value,last_grad_norm=gn)
    if rank==0:dump(run/'result.json',summary);log(summary)
    dist.destroy_process_group()

if __name__=='__main__':main()

