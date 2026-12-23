"""Checks the private-test generator with a throwaway seed: same seed gives the same tests, references are stable when nudged,
every mutant of verify.py fails, and no answer is shown in a prompt.  python privcheck.py [--seed-file F]"""
import argparse, secrets, sys, json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gen, privgen
from grade import same
from verify import M, P
def failed(a):
    sol, tests = a; f = []
    for i, t in enumerate(tests):
        try: ok = same(gen.run(sol, t['test']), t['expected_output'])
        except Exception: ok = False
        if not ok: f.append(i + 1)
    return f
if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--seed-file'); a = a.parse_args(); t0 = time.time()
    seed = Path(a.seed_file).read_text() if a.seed_file else secrets.token_hex(32)
    with ProcessPoolExecutor(4) as ex:
        x, y, z = ex.map(privgen.build, [seed, seed, secrets.token_hex(32)])
        bad = [] if x == y else ['same seed gave different tests']
        bad += [f'{k}: a test does not depend on the seed' for k in x if any(t['test'] in [u['test'] for u in z[k]] for t in x[k])]
        for k, p in P.items():
            e = json.loads((gen.Q / f"{k}_{p['slug']}" / 'example.json').read_text())['output']
            if any(same(e, t['expected_output']) for t in x[k]): bad.append(f'{k}: the example shows an answer')
        jobs = [(k, 'reference', p['sol']) for k, p in P.items()]
        for k, p in P.items():   # tiny numeric nudges must not change a result
            for o, n in (('0.044715 * x', '(0.044715 + 1e-11) * x'), ('+ 1e-5)', '+ 1e-5 + 1e-13)'), ('lr * vel[k]', 'lr * (1 + 1e-11) * vel[k]'), ('gr = g[k] * sc', 'gr = g[k] * sc * (1 + 1e-11)')):
                if o in p['sol']: jobs.append((k, 'reference nudged', p['sol'].replace(o, n)))
        for k, ms in M.items():
            for o, n in ms:
                if o != n: jobs.append((k, 'mutant ' + o[:40].replace('\n', ' ') + ' -> ' + n[:30].replace('\n', ' '), P[k]['sol'].replace(o, n) if k == '906' and '**' in o else P[k]['sol'].replace(o, n, 1)))
        jobs.append(('910', 'mutant: unmodified buggy starter', P['910']['starter']))
        R = list(ex.map(failed, [(s, x[k]) for k, _, s in jobs]))
    for (k, n, _), f in zip(jobs, R):
        if bool(f) != n.startswith('mutant'): bad.append(f'{k} {n}: ' + (f'failed tests {f}' if f else 'survived'))
    m = [bool(f) for (_, n, _), f in zip(jobs, R) if n.startswith('mutant')]
    print(sum(map(len, x.values())), 'tests; mutants caught:', sum(m), 'of', len(m), '; %.0f s' % (time.time() - t0)); print(*bad, sep='\n'); sys.exit(bool(bad))
