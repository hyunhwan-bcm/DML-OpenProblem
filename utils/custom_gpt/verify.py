"""Mutants must fail; references must pass here with this NumPy, and when the initial weights are nudged by 1e-12."""
import json, sys, re, numpy as np
from concurrent.futures import ProcessPoolExecutor
import gen
from grade import same
P={p['id']:p for p in gen.PROBLEMS}
M={'901':[('(-counts[p], p)','(-counts[p], (-p[0], -p[1]))'),('(-counts[p], p)','-counts[p]'),('< 2','< 1'),('i += 2','i += 1'),('(-counts[p], p)','(-counts[p], p[1], p[0])')],
'902':[('enumerate(merges):\n        ids','reversed(list(enumerate(merges))):\n        ids'),('"replace"','"ignore"'),('vocab[a] + vocab[b]','vocab[b] + vocab[a]')],
'903':[('+ 1e-5','+ 0'),('+ 1e-5','+ 1e-6'),('np.tril','np.ones_like'),('/ np.sqrt(D)','/ np.sqrt(C)'),('.transpose(0, 2, 1, 3).reshape(B, T, C)','.reshape(B, T, C)'),('_ln(x, p["ln2_g"]','_ln(h, p["ln2_g"]'),('q, k, v =','k, q, v ='),(' - z.max(-1, keepdims=True)',''),('+ 0.044715 * x ** 3','')],
'904':[('range(n_loops)','range(1)'),('_ln(x, params["ln_f_g"], params["ln_f_b"])[0]','x'),('+ params["wpe"][:idx.shape[1]]',''),('for _ in range(n_loops):\n        for p in params["blocks"]:','for p in params["blocks"]:\n        for _ in range(n_loops):')],
'905':[('np.add.at(g["wte"], idx, d)','g["wte"][idx] += d'),('g["wte"] += _outer(pr, f)','pass'),('pr /= B * T','pr /= B'),(' - n * (e * n).mean(-1, keepdims=True)',''),(' - (da * a).sum(-1, keepdims=True)',''),('g["W_o"] +=','g["W_o"] ='),('(1 + 3 * 0.044715 * u ** 2)','1')],
'906':[('(step + 1) / w','step / w'),('if p[k].ndim >= 2 else 0.0',''),('- lr * wd * p[k]','- wd * p[k]'),('if norm > cfg["clip"] else 1.0',''),('** (t + 1)','** (t + 2)'),('(step * batch_size + i)','(step + i)'),('losses.append(float(loss))','losses.append(float(loss) + 0.01)'),('v2[k] = b2 * v2[k] + (1 - b2) * gr ** 2','v2[k] = b2 * v2[k] + (1 - b2) * g[k] ** 2')],
'907':[('range(cfg["n_loops"])','range(1)'),('* 0.37','* 0.36'),('ids[-cfg["block_size"]:]','ids[:cfg["block_size"]]'),('(-counts[p], p)','(-counts[p], (-p[0], -p[1]))'),('else 1.0','else 0.5')],
'908':[('math.inf if math.isnan(l) else l','l'),('(res[i], i)','(res[i], -i)'),('min(b * eta, max_budget)','b * eta'),('len(order) == 1 or ',''),('max(1, len(order) // eta)','max(1, -(-len(order) // eta))'),('cost += b','cost += 1')]}
M.update(gen.MUT)
def check(a):
    pid,sol=a; f=[]
    for i,t in enumerate(json.load(open(f"{gen.Q}/{pid}_{P[pid]['slug']}/tests.json"))):
        try: ok=same(gen.run(sol,t['test']),t['expected_output'])
        except Exception: ok=False
        if not ok: f.append(i+1)
    return f
if __name__=='__main__':
    jobs=[(k,p['sol'],'reference') for k,p in P.items()]
    for k,ms in M.items():
        for a,b in ms:
            if a==b: continue
            assert a in P[k]['sol'],(k,a)
            jobs.append((k,P[k]['sol'].replace(a,b,1) if k!='906' or '**' not in a else P[k]['sol'].replace(a,b),'mutant '+a[:45].replace('\n',' ')+' -> '+b[:30].replace('\n',' ')))
    jobs.append(('910',P['910']['starter'],'mutant: unmodified buggy starter'))
    jobs.append(('907',P['907']['sol'].replace('0.1 * np.sin','(0.1 + 1e-12) * np.sin'),'reference nudged'))
    with ProcessPoolExecutor(6) as ex: R=list(ex.map(check,[j[:2] for j in jobs]))
    print('numpy',np.__version__); bad=0
    for (k,_,n),f in zip(jobs,R):
        good=(not f) if n.startswith('ref') else bool(f); bad+=not good
        if n.startswith('ref') or not good: print('ok ' if good else 'BAD',k,n,'failed tests:',f)
    print('mutants caught:',sum(bool(f) for (k,_,n),f in zip(jobs,R) if n.startswith('mutant')),'of',sum(n.startswith('mutant') for _,_,n in jobs))
    sys.exit(bad > 0)
