"""Sealed grading. The solution runs with only the test input, one fresh container per test; expected outputs stay in this
process on the host and are compared here."""
import itertools, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from grade import same
H = Path(__file__).resolve().parent; IMG = os.environ.get('DML_IMG', 'dml-bench:1'); CAP = 200_000; _n = itertools.count()
BOX = ['--network', 'none', '--memory', '3g', '--memory-swap', '3g', *(['--cpuset-cpus', os.environ['DML_CPUS']] if 'DML_CPUS' in os.environ else []), '--pids-limit', '512', '--cap-drop', 'ALL',
       '--security-opt', 'no-new-privileges', '--read-only', '--tmpfs', '/tmp:rw,size=256m,mode=1777', '-w', '/tmp', '-e', 'HOME=/tmp', '-e', 'OPENBLAS_NUM_THREADS=4']
CMD = '{ timeout -k 2 60 python3 - 2>&1 1>&3 3>&- | tail -c 4000 >&2; } 3>&1 | head -c %d' % CAP

def run_one(code, test):
    """Output of one test. Nothing about the expected output is passed in, not even its length."""
    name = f'dmlgrade-{os.getpid()}-{next(_n)}'
    src = code + '\n\nimport numpy as np\nimport math\n' + test + '\n'
    try:
        p = subprocess.run(['docker', 'run', '--rm', '-i', '--init', '--name', name, *BOX, IMG, 'sh', '-c', CMD], input=src.encode('utf-8', 'replace'), capture_output=True, timeout=120)
    except subprocess.TimeoutExpired:
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True); return '', 'timed out'
    if p.returncode >= 125: raise RuntimeError('grader: ' + p.stderr.decode('utf-8', 'replace')[-500:])
    return p.stdout.decode('utf-8', 'replace'), p.stderr.decode('utf-8', 'replace')[-800:]

def grade(code, tests, workers=4):
    with ThreadPoolExecutor(workers) as ex: outs = list(ex.map(lambda t: run_one(code, t['test']), tests))
    # bounded before comparing, so a huge output cannot stall the host
    return [{'ok': len(g) <= 4 * len(t['expected_output']) + 4000 and same(g, t['expected_output']), 'got': g[-1500:], 'err': e} for t, (g, e) in zip(tests, outs)]

def load_tests(d):
    """(tests, number whose answer the prompt does not show). A solution must pass all of them, the published example included,
    but the example alone proves nothing, so a problem without any blind test is refused. extra/<problem>.json can add tests."""
    d = Path(d); tests = json.loads((d / 'tests.json').read_text()); extra = H / 'extra' / (d.name + '.json')
    if extra.exists(): tests += json.loads(extra.read_text())
    try: ex = str(json.loads((d / 'example.json').read_text()).get('output', ''))
    except Exception: ex = ''
    blind = sum(not (ex.strip() and same(ex, t['expected_output'])) for t in tests)
    if not blind: raise ValueError(f'{d.name}: every test is answered by the example')
    return tests, blind
