"""Runs inside the grading container. stdin: {code, tests}. stdout last line: JSON results."""
import ast, json, math, re, subprocess, sys
NUM = r'(?<![A-Za-z_])[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?'
def norm(s):
    s = re.sub(r'np\.(?:float|int|bool)\w*\(([^()]*)\)', r'\1', s)
    s = re.sub(r',?\s*dtype=[\w.]+', '', s).replace('np.array', '').replace('array', '').replace('"', "'")
    return s.strip()
def skel(s): return re.sub(r'[\s,()\[\]]+', '', re.sub(NUM, '#', s))
def same(got, exp):
    a, b = norm(got), norm(exp)
    if re.sub(r'\s+', '', a) == re.sub(r'\s+', '', b): return True
    try:
        if ast.literal_eval(a) == ast.literal_eval(b): return True
    except Exception: pass
    if skel(a) != skel(b): return False
    x, y = [float(v) for v in re.findall(NUM, a)], [float(v) for v in re.findall(NUM, b)]
    return bool(y) and len(x) == len(y) and all(math.isclose(p, q, rel_tol=1e-3, abs_tol=1e-3) for p, q in zip(x, y))
if __name__ == '__main__':
    d = json.load(sys.stdin); out = []
    for t in d['tests']:
        src = d['code'] + '\n\nimport numpy as np\nimport math\n' + t['test'] + '\n'
        try:
            p = subprocess.run([sys.executable, '-c', src], capture_output=True, text=True, timeout=60, cwd='/tmp')
            got, err = p.stdout, p.stderr[-800:]
        except subprocess.TimeoutExpired: got, err = '', 'timed out after 60 s'
        out.append({'ok': same(got, t['expected_output']), 'got': got[-1500:], 'err': err})
    print(json.dumps(out))
