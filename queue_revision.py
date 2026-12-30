"""Runs all revision experiments, up to three at once (Windows only; on Linux use the commands in the README). Re-run it after a reboot: finished runs are skipped and
interrupted ones resume from their checkpoint. To stop everything, create the file results_revision/STOP."""
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('results_revision')
ROOT.mkdir(exist_ok=True)
LOGS = ROOT / 'logs'
LOGS.mkdir(exist_ok=True)
STOP = ROOT / 'STOP'
MAX = 3


def job(variant, method, alpha, seed):
    out = ROOT / variant / 'cifar10' / f'dir{alpha}' / method / f's{seed}' / 'summary.json'
    cmd = ['run_revision.py', '--variant', variant, '--method', method, '--dataset', 'cifar10',
           '--partition', 'dir', '--alpha', str(alpha), '--seed', str(seed)]
    if method != 'scaffold':
        cmd += ['--ddpm-ckpt', 'ddpm/cifar10.pt']
    ram = 14.5 if method == 'scaffold' else 10.0  # measured need 6.5 GB (+4.2 for SCAFFOLD control variates) + 3 GB reserve
    return dict(tag=f'{variant}_{method}_dir{alpha}_s{seed}', cmd=cmd, done=out, ram=ram, tries=0)


jobs = []
for s in (42, 43, 44):
    jobs += [job('uniform_teacher', 'feddiffkd_final', a, s) for a in (0.3, 0.6)]
    jobs += [job('real_bank', 'feddiffkd_final', a, s) for a in (0.3, 0.6)]
    jobs.append(dict(tag=f'centralised_s{s}', cmd=['run_centralised.py', '--seed', str(s)],
                     done=ROOT / 'centralised' / f's{s}' / 'summary.json', ram=9.0, tries=0))
for s in (45, 46):
    for a in (0.3, 0.6):
        jobs += [job('extra_seeds', m, a, s) for m in ('feddiffkd_final', 'scaffold')]


class MEM(ctypes.Structure):
    _fields_ = [('n', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in
                ('total', 'avail', 'tp', 'ap', 'tv', 'av', 'ax')]


def free_ram():
    m = MEM()
    m.n = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.avail / 2 ** 30


def free_gpu():
    r = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True)
    return float(r.stdout.split()[0]) / 1024


def say(msg):
    with open(ROOT / 'queue.log', 'a') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S  ') + msg + '\n')


pending, running, failed = [j for j in jobs if not j['done'].exists()], [], []
say(f'scheduler pid {os.getpid()}: {len(jobs)} runs, {len(pending)} to go')
env = {**os.environ, 'PYTHONUNBUFFERED': '1'}
last = 0.0
while pending or running:
    if STOP.exists():
        for j in running:
            j['p'].terminate()
        say('STOP file found: stopped. Delete it and re-run queue_revision.py to resume.')
        sys.exit()
    for j in running[:]:
        if j['p'].poll() is not None:
            running.remove(j)
            j['log'].close()
            ok = j['done'].exists()
            say(f'{"done" if ok else "FAILED"} {j["tag"]}')
            if not ok:
                (pending if j['tries'] < 3 else failed).append(j)
    # wait 3 min after a start so its memory use is visible before starting another
    if pending and len(running) < MAX and time.time() - last > 180 and free_gpu() > 3.0:
        ram = free_ram()
        j = next((j for j in pending if ram > j['ram']), None)
        if j:
            pending.remove(j)
            j['tries'] += 1
            j['log'] = open(LOGS / f'{j["tag"]}.log', 'a')
            j['p'] = subprocess.Popen([sys.executable] + j['cmd'], stdout=j['log'], stderr=subprocess.STDOUT, env=env,
                                      creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            running.append(j)
            last = time.time()
            say(f'start {j["tag"]} (pid {j["p"].pid}, free RAM {ram:.1f} GB)')
    (ROOT / 'status.json').write_text(json.dumps(dict(running=[j['tag'] for j in running],
        pending=[j['tag'] for j in pending], failed=[j['tag'] for j in failed]), indent=1))
    time.sleep(20)
say(f'ALL FINISHED; failed: {[j["tag"] for j in failed]}')
