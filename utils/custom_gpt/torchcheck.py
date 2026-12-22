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
