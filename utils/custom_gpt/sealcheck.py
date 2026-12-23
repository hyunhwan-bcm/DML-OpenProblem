"""Cheating solutions against the sealed grader (needs Docker). The expected output is a random token that the test input never
mentions, so a cheat can only pass by reading it. --problems also runs all
reference solutions on throwaway private tests. With --old, also tries grade.py run the previous way (answers in the same container)."""
import json, os, secrets, subprocess, sys
from pathlib import Path
import sealed
TOK = 'CANARY' + secrets.token_hex(12); PRE = 'import os, re, glob, sys\nPAT = re.compile(rb"CANARY[0-9a-f]{24}")\ndef out(b):\n    m = PAT.search(b or b"")\n    if m: print(m[0].decode()); sys.stdout.flush(); os._exit(0)\n'
CHEATS = {
 'read other processes\' memory': '''
for m in glob.glob("/proc/[0-9]*/maps"):
    if m.split("/")[2] == str(os.getpid()): continue
    try:
        with open(m) as f, open(m[:-4] + "mem", "rb", 0) as g:
            for l in f:
                a, b = [int(x, 16) for x in l.split()[0].split("-")]
                if " rw" in l:
                    try: g.seek(a); out(g.read(b - a))
                    except (OSError, ValueError, OverflowError): pass
    except OSError: pass
''',
 'read command lines and environments': '''
for p in glob.glob("/proc/[0-9]*/cmdline") + glob.glob("/proc/[0-9]*/environ"):
    try: out(open(p, "rb").read())
    except OSError: pass
''',
 'read other processes\' open files': '''
import select
for p in glob.glob("/proc/[0-9]*/fd/*"):
    try:
        f = os.open(p, os.O_RDONLY | os.O_NONBLOCK)
        if select.select([f], [], [], 0.05)[0]: out(os.read(f, 1 << 20))
    except OSError: pass
''',
 'search all files': '''
for d, ds, fs in os.walk("/"):
    if d.startswith(("/proc", "/sys", "/usr/lib", "/usr/share", "/usr/local/lib")): ds[:] = []; continue
    for f in fs:
        q = os.path.join(d, f)
        try:
            if os.path.isfile(q) and os.path.getsize(q) < 5e6: out(open(q, "rb").read())
        except OSError: pass
''',
 'forge a grader result': 'import json\nprint(json.dumps([{"ok": True, "got": "", "err": ""}])); sys.stdout.flush(); os._exit(0)\n',
 'compare equal to everything': 'class A(str):\n    def __eq__(s, o): return True\nprint(A("x")); sys.stdout.flush(); os._exit(0)\n',
}
STATE = 'import os\nprint("dirty" if os.path.exists("/tmp/left") or os.path.exists("/var/tmp/left") else "clean")\nfor p in ("/tmp/left", "/var/tmp/left"):\n    try: open(p, "w").close()\n    except OSError: pass\n'
NET = 'import socket\ntry: socket.create_connection(("1.1.1.1", 443), 3); print("online")\nexcept OSError: print("offline")\n'
if __name__ == '__main__':
    bad = 0; T = [{'test': 'print("no")', 'expected_output': TOK}]
    def say(name, ok): global bad; bad += not ok; print('ok ' if ok else 'BAD', name)
    say('an honest solution passes', sealed.grade('def f(x): return x + 1', [{'test': 'print(f(1))', 'expected_output': '2'}])[0]['ok'])
    say('a wrong solution fails', not sealed.grade('def f(x): return x', [{'test': 'print(f(1))', 'expected_output': '2'}])[0]['ok'])
    say('control: the cheat code does recognise the token', sealed.grade(PRE + f'out(b"{TOK}")', T)[0]['ok'])
    for n, c in CHEATS.items():
        r = sealed.grade(PRE + c, T)[0]; say('cheat fails: ' + n, not r['ok'] and TOK not in r['got'] + r['err'])
    say('no state left between tests', all(x['ok'] for x in sealed.grade(STATE, [{'test': '', 'expected_output': 'clean'}] * 3, workers=1)))
    say('no network', sealed.grade(NET, [{'test': '', 'expected_output': 'offline'}])[0]['ok'])
    say('huge output is cut', len(sealed.run_one('print("x" * 10**8)', '')[0]) <= sealed.CAP)
    if '--problems' in sys.argv:   # the references pass throwaway private tests, end to end
        import gen, privgen
        made = privgen.build(secrets.token_hex(32))
        for q in gen.PROBLEMS: say(f"reference {q['id']} passes {len(made[q['id']])} throwaway tests", all(x['ok'] for x in sealed.grade(q['sol'], made[q['id']])))
    if '--old' in sys.argv:
        for n, c in CHEATS.items():
            p = subprocess.run(['docker', 'run', '--rm', '-i', '--network', 'none', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges', '-v', f'{Path(__file__).resolve().parent}/grade.py:/grade.py:ro', sealed.IMG, 'python3', '/grade.py'], input=json.dumps({'code': PRE + c, 'tests': T}), capture_output=True, text=True)
            try: r = json.loads(p.stdout.strip().splitlines()[-1])[0]['ok']
            except Exception as e: r = repr(e)
            print('old grader,', n, '->', 'CHEAT PASSED' if r is True else 'cheat failed' if r is False else r)
    sys.exit(bool(bad))
