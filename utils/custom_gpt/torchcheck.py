"""Independent PyTorch versions (F.layer_norm, scaled_dot_product_attention, autograd, torch.optim.AdamW) against the references."""
import numpy as np, torch, torch.nn.functional as F, gen
torch.set_default_dtype(torch.float64)
ns={}; exec(gen.GRAD+gen.GPT[len(gen.FWD):]+gen.TRAIN+gen.MK,ns)
def tt(P): return {k:([{a:torch.tensor(b,requires_grad=True) for a,b in x.items()} for x in v] if k=='blocks' else torch.tensor(v,requires_grad=True)) for k,v in P.items()}
def fwd(i,P,h,L):
    ln=lambda x,g,b:F.layer_norm(x,x.shape[-1:],g,b,1e-5); x=P['wte'][i]+P['wpe'][:i.shape[1]]; B,T,C=x.shape
    for _ in range(L):
        for p in P['blocks']:
            q,k,v=[z.view(B,T,h,C//h).transpose(1,2) for z in (ln(x,p['ln1_g'],p['ln1_b'])@p['W_qkv']).split(C,-1)]
            x=x+F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(B,T,C)@p['W_o']
            x=x+F.gelu(ln(x,p['ln2_g'],p['ln2_b'])@p['W_1']+p['b_1'],approximate='tanh')@p['W_2']+p['b_2']
    return ln(x,P['ln_f_g'],P['ln_f_b'])@P['wte'].T
worst=0;n=0
for V,Lm,C,nb,h,L,B,T in [(5,6,4,1,1,1,1,3),(5,6,4,2,2,3,2,6),(11,8,12,3,3,2,3,7),(7,9,8,1,4,4,2,9),(3,4,4,0,2,1,1,2)]:
    P=ns['gpt'](V,Lm,C,nb); i=(np.arange(B*T)**2%V).reshape(B,T); t=((np.arange(B*T)**2+3)%V).reshape(B,T); Q=tt(P)
    lo=fwd(torch.tensor(i),Q,h,L); l=F.cross_entropy(lo.reshape(-1,V),torch.tensor(t).reshape(-1)); l.backward(); r,g=ns['gpt_loss_and_grads'](i,t,P,h,L)
    ds=[abs(lo.detach().numpy()-ns['gpt_forward'](i,P,h,L)).max(),abs(l.item()-r)]
    ds+=[abs(Q[k].grad.numpy()-g[k]).max() for k in g if k!='blocks']+[abs(Q['blocks'][j][k].grad.numpy()-b[k]).max() for j,b in enumerate(g['blocks']) for k in b]
    worst=max(worst,*ds); n+=len(ds)
print('forward+loss+grads vs torch: max abs diff %.1e over %d arrays'%(worst,n)); assert worst<1e-10
e={}; exec(gen.BIGRAM,e); cfg=e['cfg']; P=e['P']; q,l=ns['train'](P,e['lg'],e['tok'],cfg)
W,b=[torch.tensor(P[k],requires_grad=True) for k in 'Wb']; o=torch.optim.AdamW([dict(params=[W],weight_decay=cfg['weight_decay']),dict(params=[b],weight_decay=0.)],betas=cfg['betas'],eps=cfg['eps']); L=[]
for s in range(cfg['steps']):
    x,y=ns['get_batch'](e['tok'],s,2,4); z=F.cross_entropy((W[torch.tensor(x)]+b).reshape(-1,5),torch.tensor(y).reshape(-1)); o.zero_grad(); z.backward(); L.append(z.item())
    nr=torch.sqrt((W.grad**2).sum()+(b.grad**2).sum()); 
    if nr>cfg['clip']:
        for w in (W,b): w.grad*=cfg['clip']/nr
    for gr in o.param_groups: gr['lr']=float(ns['lr_at'](s,cfg))
    o.step()
d=max(abs(np.array(L)-l).max(),abs(W.detach().numpy()-q['W']).max(),abs(b.detach().numpy()-q['b']).max()); print('train vs torch AdamW: %.1e'%d); assert d<1e-9

# 914 and 915 against module-style PyTorch versions
ns2={}; exec(next(p for p in gen.PROBLEMS if p['id']=='914')['sol']+gen.MK,ns2); ns3={}; exec(next(p for p in gen.PROBLEMS if p['id']=='915')['sol'],ns3)
T_=torch.tensor
def ln(x,P): return F.layer_norm(x,x.shape[-1:],T_(P['ln_f_g']),T_(P['ln_f_b']),1e-5)
def blocks(x,ps,h):
    for p in ps:
        p={k:T_(v) for k,v in p.items()}; B,T,C=x.shape; n=lambda z,a:F.layer_norm(z,z.shape[-1:],p[a+'_g'],p[a+'_b'],1e-5)
        q,k,v=[z.view(B,T,h,C//h).transpose(1,2) for z in (n(x,'ln1')@p['W_qkv']).split(C,-1)]
        x=x+F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(B,T,C)@p['W_o']; x=x+F.gelu(n(x,'ln2')@p['W_1']+p['b_1'],approximate='tanh')@p['W_2']+p['b_2']
    return x
W,blk,worst,seen=ns2['W'],ns2['blk'],0,set()
for V,C,nb,h,L,B,T,gb in [(5,4,1,1,1,1,3,0.),(5,4,2,2,4,2,5,1.),(11,12,2,3,3,3,6,.5),(7,8,1,4,6,2,4,-.3)]:
    P=dict(ns2['gpt'](V,8,C,nb),gate_w=2*W(77,C),gate_b=gb); i=(np.arange(B*T)**2%V).reshape(B,T); t=((np.arange(B*T)**2+3)%V).reshape(B,T)
    x=T_(P['wte'])[T_(i)]+T_(P['wpe'])[:T]; H=[]
    for _ in range(L): x=ln(blocks(x,P['blocks'],h),P); H.append(x)
    lam=torch.stack([torch.sigmoid(z@T_(P['gate_w'])+gb) for z in H]); surv=torch.cat([torch.ones(1,B,T),torch.cumprod(1-lam,0)]); pr=torch.cat([(surv[:-1]-surv[1:])[:-1],surv[L-1:L]])
    lo=torch.stack(H)@T_(P['wte']).T; ce=torch.stack([F.cross_entropy(z.reshape(-1,V),T_(t).reshape(-1),reduction='none').view(B,T) for z in lo])
    o=ns2['looped_loss'](i,t,P,h,L,.3); ent=torch.distributions.Categorical(probs=pr.permute(1,2,0)).entropy()
    worst=max(worst,abs(o['exit_probs']-pr.numpy()).max(),abs(np.array(o['loop_losses'])-ce.mean((1,2)).numpy()).max(),abs(o['loss']-((pr*ce).sum(0)-.3*ent).mean().item()))
    for q in (0.,.2,.5,.8,1.):
        z,e=ns2['early_exit'](i,P,h,L,q)
        for b in range(B):
            for j in range(T):
                c=0.; m=0
                while m<L-1 and (c:=c+pr[m,b,j].item())<q: m+=1
                seen.add(m+1); assert e[b,j]==m+1; worst=max(worst,abs(z[b,j]-lo[m,b,j].numpy()).max())
print('914 vs torch: %.1e, exit loops seen'%worst,sorted(seen)); assert worst<1e-10
worst=0
for V,C,a,b,c,h,M,B,T,sc,tol in [(5,4,1,2,1,2,3,2,3,1.,0.),(7,8,0,1,2,4,40,2,5,.2,1e-3),(11,12,2,1,0,3,40,1,6,.1,.05),(5,4,1,0,1,1,0,1,2,1.,0.)]:
    P=dict(ns2['gpt'](V,8,C,0),W_adapt=sc*W(88,2*C,C),prelude=[blk(10*i+5,C) for i in range(a)],core=[blk(10*i+105,C) for i in range(b)],coda=[blk(10*i+205,C) for i in range(c)]); i=(np.arange(B*T)**2%V).reshape(B,T); s=T_(W(9,B,T,C)); n=0
    e=blocks(T_(P['wte'])[T_(i)]+T_(P['wpe'])[:T],P['prelude'],h)
    for _ in range(M):
        old,s=s,blocks(F.linear(torch.cat([s,e],-1),T_(P['W_adapt']).T),P['core'],h); n+=1
        if ((s-old).norm(dim=-1)/s.norm(dim=-1)).max()<tol: break
    z=F.linear(ln(blocks(ln(s,P),P['coda'],h),P),T_(P['wte'])).numpy(); r,k=ns3['recurrent_forward'](i,P,h,M,W(9,B,T,C),tol); assert k==n; worst=max(worst,abs(r-z).max())
print('915 vs torch: %.1e'%worst); assert worst<1e-10
