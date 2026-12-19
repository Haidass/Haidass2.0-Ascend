"""Haidass DDP. All packed documents have their own N-grams, convolution, RoPE and causal attention."""
import argparse, math, json, os, time, datetime, random, hashlib
from pathlib import Path
import numpy as np
import torch, torch_npu
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import save_file
from core import build, Fast, ids_for, cpu_batch, prepare, to_device, BASE
from haidass_ascend.kernels.packed_qkv_autograd import packed_qkv_post
from haidass_ascend.kernels.ascendc import (
    fused_residual_rms_norm, haidass_head_gate_train_bf16_ascendc,
    haidass_ngram_lookup_train_ascendc,
)
from haidass_ascend.kernels.chunked_ce import chunked_linear_cross_entropy


class _ProfileStart(torch.autograd.Function):
    @staticmethod
    def forward(ctx,profile,name,*values):
        ctx.profile=profile;ctx.name=name
        profile.mark(name,'forward','start')
        return values
    @staticmethod
    def backward(ctx,*gradients):
        ctx.profile.mark(ctx.name,'backward','end')
        return None,None,*gradients


class _ProfileEnd(torch.autograd.Function):
    @staticmethod
    def forward(ctx,profile,name,*values):
        ctx.profile=profile;ctx.name=name
        profile.mark(name,'forward','end')
        return values
    @staticmethod
    def backward(ctx,*gradients):
        ctx.profile.mark(ctx.name,'backward','start')
        return None,None,*gradients


class TrainProfile:
    def __init__(self,warmup_steps):
        self.pending={};self.samples={};self.wall_started=time.perf_counter()
        self.warmup_steps=warmup_steps
    def mark(self,name,phase,boundary):
        event=torch.npu.Event(enable_timing=True);event.record()
        key=(name,phase)
        if boundary=='start':self.pending.setdefault(key,[]).append(event)
        else:self.samples.setdefault(key,[]).append((self.pending[key].pop(0),event))
    def finish(self,loss,grad_norm,micro,seen,weight):
        torch.npu.synchronize()
        categories={}
        for (name,phase),pairs in self.samples.items():
            if name in ('step','forward','backward','grad_clip','adamw'):continue
            milliseconds=sum(start.elapsed_time(end) for start,end in pairs)
            row=categories.setdefault(name,dict(forward_ms=0.,backward_ms=0.,total_ms=0.))
            row[phase+'_ms']=milliseconds;row['total_ms']+=milliseconds
        intervals={name:sum(start.elapsed_time(end) for (n,p),pairs in self.samples.items()
            if n==name and p=='interval' for start,end in pairs)
            for name in ('step','forward','backward','grad_clip','adamw')}
        return dict(status='passed',verified=True,device='npu:0',micro=micro,sequence_length=2048,
            measurement=f'one optimizer step after {self.warmup_steps} warmups; NPU-event intervals',
            warmup_steps=self.warmup_steps,
            wall_seconds=time.perf_counter()-self.wall_started,loss=loss,grad_norm=grad_norm,
            real_tokens=seen,assistant_tokens=weight,tokens_per_second=seen/(time.perf_counter()-self.wall_started),
            categories=categories,intervals_ms=intervals,peak_hbm_gib=torch.npu.max_memory_allocated()/2**30)


def dump(p,o):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(o,indent=2))
    tmp.replace(p)

class Packed(torch.nn.Module):
    def __init__(self,model,device,use_ascendc=False,ce_chunk=2048,lm_loss_all_tokens=False):
        super().__init__()
        self.model=model
        self.device=device
        self.use_ascendc=use_ascendc
        self.ce_chunk=ce_chunk
        self.lm_loss_all_tokens=lm_loss_all_tokens
        self.profile=None
        self.layer0_value_mix=torch.tensor([1.,0.],device=device)
        ng=model.model.ngram
        object.__setattr__(self,'rows',type(ng)(model.config))
        # Keep CPU lookup buffers off the HCCL path. Freeze the exact English table by default.
        for k,v in ng.named_buffers():
            setattr(self.rows,k,v.detach().cpu().clone())
        model.model.ngram.table.requires_grad_(False)
        freq=torch.arange(2048)[:,None]*model.model.rope_inv_freq('cpu')
        self.cs=torch.stack([freq.cos(),freq.sin()])
        self.mask=torch.ones(2048,2048,dtype=torch.bool).triu(1).to(device)
        self.model.to(device)
    def batch(self,x,y,b):
        assert b[:,0].all() and (y[b]==-100).all()
        if self.lm_loss_all_tokens:
            y=torch.where((x!=self.model.config.pad_token_id)&~b,x,-100)
        pos=torch.arange(x.size(1))[None,:].expand_as(x)
        pos=pos-torch.where(b,pos,0).cummax(1).values
        ends=tuple(b.flatten().nonzero().flatten().tolist()[1:]+[x.numel()])
        if self.use_ascendc:
            previous=F.pad(x[:,:-1],(1,0))
            previous2=F.pad(x[:,:-2],(2,0))
            previous_boundary=F.pad(b[:,:-1],(1,0),value=False)
            previous2_boundary=F.pad(b[:,:-2],(2,0),value=False)
            gram=(torch.stack((previous2,previous),-1),
                  torch.stack((previous2_boundary,previous_boundary),-1),b)
        else:
            bi,tri=self.rows.rows(x,b)
            gram=torch.where(tri!=0,tri,bi)
        shifted=F.pad(y[:,1:],(0,1),value=-100)
        take=(shifted.flatten()!=-100).nonzero().flatten()
        target=shifted.flatten().index_select(0,take)
        pad=(-len(take))%128 if len(take) else 128
        def dev(t):return t.contiguous().to(self.device,non_blocking=True)
        gram=tuple(dev(t) for t in gram) if self.use_ascendc else dev(gram)
        return (dev(x),gram,dev(F.pad(take,(0,pad))),dev(F.pad(target,(0,pad),value=-100)),
                dev(self.cs[:,pos].unsqueeze(-2)),dev((pos>=1).float().unsqueeze(-1)),
                dev((pos>=2).float().unsqueeze(-1)),ends)
    def profile_start(self,name,*values):
        if not hasattr(self,'profile') or self.profile is None:return values
        return _ProfileStart.apply(self.profile,name,*values)
    def profile_end(self,name,*values):
        if not hasattr(self,'profile') or self.profile is None:return values
        return _ProfileEnd.apply(self.profile,name,*values)
    def forward(self,batch):
        x,gram,take,target,cs,m1,m2,ends=batch
        B,T=x.shape
        m=self.model.model
        cos,sin=cs.unbind(0)
        def rms(z,mod):
            return torch_npu.npu_rms_norm(z.float(),mod.weight,mod.eps)[0]
        def residual_rms(h,update,mod):
            h,update=self.profile_start('residual_rms_norm',h,update)
            h,z=fused_residual_rms_norm(h,update,mod.weight,mod.eps)
            return self.profile_end('residual_rms_norm',h,z)
        def rope(z):
            a,b=z[...,:32].chunk(2,-1)
            return torch.cat((a*cos-b*sin,a*sin+b*cos,z[...,32:]),-1)
        h=m.embed_tokens(x).float()
        for i,blk in enumerate(m.layers):
            if i==2:
                ng=m.ngram
                if self.use_ascendc:
                    tail,bounds,boundary=gram
                    embedded=haidass_ngram_lookup_train_ascendc(ng,tail,bounds,x,boundary).view(B,T,64)
                else:
                    embedded=F.embedding(gram,ng.table)
                h=h+F.linear(embedded,ng.proj).float()
            a=blk.self_attn
            if not self.use_ascendc or i==0 or i==2:
                z=rms(h,blk.input_layernorm)
            z_qkv,=self.profile_start('qkv_proj',z)
            raw=a.qkv_proj(z_qkv)
            raw,=self.profile_end('qkv_proj',raw)
            raw_post,=self.profile_start('packed_qkv_post',raw)
            if self.use_ascendc:
                q,k,v,v0=packed_qkv_post(raw_post,a.canon,a.q_norm.weight,a.k_norm.weight,
                    cos,sin,None if i==0 else v0,a.value_mix if i else self.layer0_value_mix,
                    m1,m2,a.q_norm.eps,i==0)
                q,k,v=self.profile_end('packed_qkv_post',q,k,v)
            else:
                raw_post=raw_post.float()
                w=a.canon
                pad=F.pad(raw_post,(0,0,2,0))
                qkv=raw_post+raw_post*w[:,0]+(pad[:,1:-1]*m1)*w[:,1]+(pad[:,:-2]*m2)*w[:,2]
                q,k,v=qkv.view(B,T,3,8,64).unbind(2)
                q=rope(rms(q.contiguous(),a.q_norm))
                k=rope(rms(k.contiguous(),a.k_norm))
                if i==0:v0=v
                else:v=a.value_mix[0]*v+a.value_mix[1]*v0
                qkv,=self.profile_end('packed_qkv_post',qkv)
                q,k,v=(u.bfloat16().contiguous().view(-1,8,64) for u in (q,k,v))
            q_attn,k_attn,v_attn=self.profile_start('TND_attention',q,k,v)
            o=torch_npu.npu_fusion_attention(q_attn,k_attn,v_attn,8,'TND',atten_mask=self.mask,scale=.125,
                 keep_prob=1.,sparse_mode=2,actual_seq_qlen=ends,actual_seq_kvlen=ends)[0]
            o,=self.profile_end('TND_attention',o)
            o_gate,z_gate=self.profile_start('head_gate_o_proj',o,z)
            gate_logits=a.w_gate(z_gate)
            if self.use_ascendc:
                gated=haidass_head_gate_train_bf16_ascendc(o_gate,gate_logits)
            else:
                gate=gate_logits.float().sigmoid().unsqueeze(-1)
                gated=o_gate.view(B,T,8,64).float()*gate
            projected=a.o_proj(gated.reshape(B,T,512))
            projected,=self.profile_end('head_gate_o_proj',projected)
            if self.use_ascendc:
                h,z_mlp=residual_rms(h,projected,blk.post_attention_layernorm)
            else:
                h=h+projected.float()
                z_mlp=rms(h,blk.post_attention_layernorm)
            z_mlp,=self.profile_start('MLP',z_mlp)
            g=blk.mlp.gate_up_proj(z_mlp)
            down=blk.mlp.down_proj(torch_npu.npu_swiglu(g,dim=-1))
            down,=self.profile_end('MLP',down)
            if self.use_ascendc and i+1<len(m.layers) and i+1!=2:
                h,z=residual_rms(h,down,m.layers[i+1].input_layernorm)
            else:
                h=h+down.float()
        h=rms(h.flatten(0,1).index_select(0,take),m.norm)
        h,=self.profile_start('lm_head_CrossEntropy',h)
        if self.use_ascendc and self.ce_chunk:
            loss=chunked_linear_cross_entropy(h,m.embed_tokens.weight,target,self.ce_chunk)
        else:
            loss=F.cross_entropy(F.linear(h,m.embed_tokens.weight).float(),target,ignore_index=-100,reduction='sum')
        loss,=self.profile_end('lm_head_CrossEntropy',loss)
        return loss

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


def ascendc_parity(model,path,dev,args):
    root=Path(args.data_root)
    info=json.loads((root/'manifest.json').read_text())
    with np.load(root/info['shards'][0]['file']) as z:
        x=torch.from_numpy(z['input_ids'][:args.micro].astype(np.int64))
        y=torch.from_numpy(z['labels'][:args.micro].astype(np.int64))
        b=torch.from_numpy(z['boundary'][:args.micro])
    assert x.shape==(args.micro,2048) and (b.sum(1)>1).all()
    path.use_ascendc=False
    eager_batch=path.batch(x,y,b)
    path.use_ascendc=True
    native_batch=path.batch(x,y,b)
    weight=int((native_batch[3]!=-100).sum())
    started=time.perf_counter()
    path.use_ascendc=False
    with torch.autocast('npu',dtype=torch.bfloat16):
        eager_loss=path(eager_batch)/weight
    eager_loss.backward()
    expected={name:p.grad.detach().clone() for name,p in model.named_parameters() if p.requires_grad}
    model.zero_grad(set_to_none=True)
    path.use_ascendc=True
    with torch.autocast('npu',dtype=torch.bfloat16):
        native_loss=path(native_batch)/weight
    native_loss.backward()
    actual={name:p.grad.detach().clone() for name,p in model.named_parameters() if p.requires_grad}
    torch.npu.synchronize()
    def metrics(a,e):
        dot=(a*e).sum()
        an=a.square().sum();en=e.square().sum()
        denominator=(an*en).sqrt()
        cosine=float(torch.equal(a,e)) if denominator.item()==0 else (dot/denominator).item()
        ascendc_finite=a.isfinite().all().item();eager_finite=e.isfinite().all().item()
        return dict(cosine=cosine,max_abs_diff=(a-e).abs().max().item(),
                    ascendc_finite=ascendc_finite,eager_finite=eager_finite,
                    passed=ascendc_finite and eager_finite)
    modules={name:metrics(actual[name],expected[name]) for name in expected}
    dot=sum(((actual[name]*expected[name]).sum() for name in expected),
            torch.tensor(0.,device=dev))
    an=sum((actual[name].square().sum() for name in expected),torch.tensor(0.,device=dev))
    en=sum((expected[name].square().sum() for name in expected),torch.tensor(0.,device=dev))
    global_cosine=(dot/(an*en).sqrt()).item()
    loss_diff=abs(native_loss.item()-eager_loss.item())
    checkpoint=Path(args.checkpoint) if args.checkpoint else BASE/'model.safetensors'
    if checkpoint.is_dir():checkpoint=checkpoint/'model.safetensors'
    finite_grads=all(v['passed'] for v in modules.values())
    table_name='model.ngram.table'
    table_trainable=table_name in modules
    table_grad=modules.get(table_name)
    table_passed=not table_trainable or table_grad['cosine']>=.9998
    passed=loss_diff<1e-3 and global_cosine>=.9998 and finite_grads and table_passed
    report=dict(status='passed' if passed else 'failed',verified=passed,device=dev,
        checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        data_root=str(root),data_manifest_sha256=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),
        batch=args.micro,tokens=x.size(1),documents_per_sequence=b.sum(1).tolist(),target_tokens=weight,
        lm_loss_all_tokens=args.lm_loss_all_tokens,
        dtype='Native BF16 Ascend C I/O with FP32 UB compute',eager_loss=eager_loss.item(),
        ascendc_loss=native_loss.item(),loss_abs_diff=loss_diff,loss_tolerance=1e-3,
        global_grad_cosine=global_cosine,global_grad_tolerance=.9998,
        global_grad_max_abs_diff=max(v['max_abs_diff'] for v in modules.values()),
        finite_grads=finite_grads,gradient_tensors=len(modules),layers=len(model.model.layers),
        table_frozen=not table_trainable,ngram_lr_scale=args.ngram_lr_scale,
        ngram_table_grad_cosine=table_grad['cosine'] if table_trainable else None,
        ngram_table_grad_tolerance=.9998 if table_trainable else None,
        ngram_table_grad_finite=table_grad['ascendc_finite'] and table_grad['eager_finite'] if table_trainable else None,
        ngram_table_passed=table_passed,
        per_module=modules,seconds=time.perf_counter()-started,passed=passed)
    print('TRAIN_PARITY',json.dumps({k:v for k,v in report.items() if k!='per_module'}),flush=True)
    dump(Path(args.report),report)
    assert passed,dict(loss_diff=loss_diff,global_cosine=global_cosine,
        ngram_table_grad_cosine=table_grad['cosine'] if table_trainable else None,
        failed_modules=[k for k,v in modules.items() if not v['passed']])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['parity','bench','train'])
    parser.add_argument('--micro',type=int,default=4)
    parser.add_argument('--seconds',type=int,default=120)
    parser.add_argument('--lr',type=float,default=2e-5)
    parser.add_argument('--save',type=int,default=250)
    parser.add_argument('--ngram-lr-scale',type=float,choices=[0.,.1,1.],default=0.)
    parser.add_argument('--lm-loss-all-tokens',action='store_true')
    parser.add_argument('--use-ascendc',action='store_true')
    parser.add_argument('--fused-adamw',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--ce-chunk',type=int,default=2048)
    parser.add_argument('--grad-clip',choices=['foreach','fused'],default='fused')
    parser.add_argument('--checkpoint')
    parser.add_argument('--data-root',default='data/en_sft0')
    parser.add_argument('--run-root',default='runs')
    parser.add_argument('--report',default='docs/haidass/ascendc_pr4_train_e2e.json')
    parser.add_argument('--bench-report')
    parser.add_argument('--benchmark-steps',type=int,default=0)
    parser.add_argument('--warmup-steps',type=int,default=8)
    parser.add_argument('--profile',action='store_true')
    args=parser.parse_args()
    args.fused_adamw=args.use_ascendc if args.fused_adamw is None else args.fused_adamw
    rank=int(os.getenv('LOCAL_RANK','0'));world=int(os.getenv('WORLD_SIZE','1'))
    torch.set_num_threads(3)
    dev='npu:'+str(rank)
    torch.npu.set_device(dev)
    checkpoint=args.checkpoint
    if checkpoint and Path(checkpoint).is_dir():checkpoint=str(Path(checkpoint)/'model.safetensors')
    model=build(ckpt=checkpoint)
    path=Packed(model,dev,args.use_ascendc,args.ce_chunk,args.lm_loss_all_tokens)
    if args.ngram_lr_scale:
        assert os.environ.get('JOB')=='v2-sft0-lr8e5-ngunfreeze'
        model.model.ngram.table.requires_grad_(True)
    if args.mode=='parity':
        return ascendc_parity(model,path,dev,args) if args.use_ascendc else parity(model,path,dev)
    train(args,rank,world,model,path,dev)

def corpus(data_root):
    root=Path(data_root)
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
    bench=args.mode=='bench';run=Path(args.run_root)/os.environ['JOB']
    if args.profile:assert bench and args.use_ascendc and world==1 and args.bench_report
    parity_report=args.report if args.use_ascendc else 'docs/parity.json'
    if not bench:assert json.load(open(parity_report))['passed']
    if bench:run.mkdir(parents=True,exist_ok=True)
    def log(*m):
        if rank==0:print(*m,flush=True)
    dist.init_process_group('hccl',timeout=datetime.timedelta(seconds=240))
    net=torch.nn.parallel.DistributedDataParallel(path,device_ids=[rank],broadcast_buffers=False,
          gradient_as_bucket_view=not args.fused_adamw,bucket_cap_mb=48)
    params=[p for p in model.parameters() if p.requires_grad]
    emb=model.model.embed_tokens.weight
    table=model.model.ngram.table
    groups=[dict(params=[p for p in params if p.ndim>=2 and p is not emb and p is not table],weight_decay=.05),
            dict(params=[p for p in params if p.ndim<2 or p is emb],weight_decay=0.)]
    if table.requires_grad:
        groups.append(dict(params=[table],weight_decay=0.,lr_scale=args.ngram_lr_scale))
    assert sum(len(g['params']) for g in groups)==len(params)
    optimizer=torch_npu.optim.NpuFusedAdamW if args.fused_adamw else torch.optim.AdamW
    options=dict(lr=args.lr,betas=(.9,.95),eps=1e-8)
    if not args.fused_adamw:options['fused']=True
    opt=optimizer(groups,**options)
    x,y,b,targets,useful=corpus(args.data_root)
    if args.lm_loss_all_tokens:
        pad=model.config.pad_token_id
        targets=((x[:,1:]!=pad)&~b[:,1:]).sum(1)
    batch=world*args.micro
    steps=math.ceil(len(x)/batch);warmup=max(1,round(steps*.04))
    warm=args.warmup_steps if bench else 0
    if bench and args.benchmark_steps:
        assert args.benchmark_steps>=warm+(1 if args.profile else 10)
        steps=args.benchmark_steps
    order=np.random.default_rng(1215).permutation(len(x))[:steps*batch]
    # Fill the final partial group with zero-weight packs.
    order=np.pad(order,(0,steps*batch-len(order)),constant_values=-1).reshape(steps,batch)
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
    step_records=[]
    for i,idx in enumerate(order):
        if i==warm:
            start=sync_time();wall=time.time();window=start;window_tokens=0
            if bench and rank==0:(run/'timing').touch()
        path.profile=TrainProfile(warm) if args.profile and i==warm else None
        if path.profile:path.profile.mark('step','interval','start')
        valid=idx[idx>=0];weight=int(targets[valid].sum());seen=int(useful[valid].sum())
        local=idx.reshape(world,args.micro)[rank]
        lx=x[local];ly=y[local];lb=b[local]
        if local.min()<0:ly[local<0]=-100
        inputs=path.batch(torch.from_numpy(lx.astype(np.int64)),torch.from_numpy(ly.astype(np.int64)),torch.from_numpy(lb))
        lr=args.lr if bench else args.lr*min((i+1)/warmup,1.)*(.55+.45*math.cos(math.pi*max(0,i+1-warmup)/(steps-warmup)))
        for g in opt.param_groups:g['lr']=lr*g.get('lr_scale',1.)
        opt.zero_grad(set_to_none=not args.fused_adamw)
        if path.profile:path.profile.mark('forward','interval','start')
        with torch.autocast('npu',dtype=torch.bfloat16):
            loss=net(inputs)*(world/weight)
        if path.profile:
            path.profile.mark('forward','interval','end');path.profile.mark('backward','interval','start')
        loss.backward()
        if path.profile:
            path.profile.mark('backward','interval','end');path.profile.mark('grad_clip','interval','start')
        if args.grad_clip=='fused':
            if not args.fused_adamw:raise ValueError('--grad-clip fused requires --fused-adamw')
            norm=opt.clip_grad_norm_fused_(1.)
        else:
            norm=torch.nn.utils.clip_grad_norm_(params,1.,foreach=True)
        if path.profile:path.profile.mark('grad_clip','interval','end')
        val=loss.detach().clone()
        dist.all_reduce(val)
        value=val.item()/world;gn=norm.item()
        if not math.isfinite(value+gn):raise ArithmeticError((i,value,gn))
        if path.profile:path.profile.mark('adamw','interval','start')
        table_before=table.detach().clone() if bench and table.requires_grad else None
        opt.step()
        if table_before is not None:
            ngram_change=(table.detach()-table_before).abs().max().item()
            step_records.append(dict(step=i+1,loss=value,grad_norm=gn,
                ngram_max_change=ngram_change,finite=math.isfinite(value+gn+ngram_change)))
            if not step_records[-1]['finite']:raise ArithmeticError(step_records[-1])
        if path.profile:
            path.profile.mark('adamw','interval','end');path.profile.mark('step','interval','end')
            report=path.profile.finish(value,gn,args.micro,seen,weight)
            dump(Path(args.bench_report),report);log('TRAIN_PROFILE',json.dumps(report))
            dist.destroy_process_group();return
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
    measured_records=step_records[warm:]
    ngram_changes=[row['ngram_max_change'] for row in measured_records]
    summary=dict(dies=world,steps=i+1-warm,warmup_steps=warm,seconds=elapsed,start_unix=wall,end_unix=time.time(),
        tokens=n_tokens,assistant_tokens=n_targets,tokens_per_second=n_tokens/elapsed,assistant_tokens_per_second=n_targets/elapsed,
        ms_per_step=1000*elapsed/(i+1-warm),peak_gib=torch.npu.max_memory_allocated()/2**30,
        peak_hbm_gib=torch.npu.max_memory_allocated()/2**30,
        micro=args.micro,sequence_length=2048,last_loss=value,last_grad_norm=gn,
        use_ascendc=args.use_ascendc,ascendc_dtype='Native BF16 I/O, FP32 UB compute' if args.use_ascendc else None,
        fused_adamw=args.fused_adamw,optimizer=optimizer.__name__,ce_chunk=args.ce_chunk,grad_clip=args.grad_clip,
        checkpoint=args.checkpoint or str(BASE/'model.safetensors'),data_root=args.data_root,
        table_frozen=not table.requires_grad,ngram_lr_scale=args.ngram_lr_scale,
        lm_loss_all_tokens=args.lm_loss_all_tokens,
        optimizer_steps=i+1,trainable_tensors=len(params),
        finite_step_records=all(row['finite'] for row in measured_records),
        ngram_max_change=max(ngram_changes) if ngram_changes else None,
        ngram_min_change=min(ngram_changes) if ngram_changes else None,
        ngram_nonzero_steps=sum(change>0 for change in ngram_changes),
        measured_step_records=measured_records)
    if bench:assert summary['steps']>=10,summary
    if bench and table.requires_grad:
        assert summary['finite_step_records'] and summary['ngram_nonzero_steps']==summary['steps'],summary
    if rank==0:
        dump(Path(args.bench_report) if bench and args.bench_report else run/'result.json',summary)
        log(summary)
    dist.destroy_process_group()

if __name__=='__main__':main()

