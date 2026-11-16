"""
Run a grid of experiments, skipping finished runs and resuming interrupted ones.

Presets (7 methods = 5 baselines + FedDiffKD with and without FID):
    core      CIFAR-10 x {Dir 0.3, Dir 0.6, Dir 1.0, IID} x 7 methods x 3 seeds   =  84 runs
              (answers "one dataset, one alpha": heterogeneity sweep on the paper's dataset)
    datasets  {CIFAR-100, Fashion-MNIST, PathMNIST} x Dir 0.6 x 7 methods x 3 seeds = 63 runs
              (generalization to other datasets at the paper's alpha)
    full      4 datasets x 4 partitions x 7 methods x 3 seeds                       = 336 runs
Runs are ordered seed-first, so after the first pass (seed 42) every cell has one number.

    python run_sweep.py --dry-run                            # list runs and what is already done
    python run_sweep.py --parallel 4                         # core preset, 4 runs at once on one GPU
    python run_sweep.py --preset datasets --parallel 4
    python run_sweep.py --methods feddiffkd feddiffkd_nofid  # override any axis of the preset
    python run_sweep.py --shard 0/2                          # this machine runs half ...

FedDiffKD runs need ddpm/<dataset>.pt (train_ddpm.py) and, for 'feddiffkd', fid/<dataset>.json
(per_class_fid.py); jobs whose files are missing are skipped with a message.
Extra arguments after `--` go to every run.py call, e.g.
    python run_sweep.py --preset datasets -- --fid-weighting relative
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PARTITIONS = {'iid': ('iid', None), 'dir0.3': ('dir', 0.3), 'dir0.6': ('dir', 0.6), 'dir1.0': ('dir', 1.0),
              'dir0.5': ('dir', 0.5)}  # dir0.5 kept for old results; not in any preset
METHODS = ['fedavg', 'fedprox', 'scaffold', 'fednova', 'feddf', 'feddiffkd_nofid', 'feddiffkd', 'feddiffkd_scaffold',
           'feddiffkd_final', 'fedftg']
DEFAULT_METHODS = METHODS[:7]  # presets: the 7 methods of the original grid; pick others with --methods
PRESETS = {
    'core': dict(datasets=['cifar10'], partitions=['dir0.3', 'dir0.6', 'dir1.0', 'iid']),
    'datasets': dict(datasets=['cifar100', 'fmnist', 'pathmnist'], partitions=['dir0.6']),
    'full': dict(datasets=['cifar10', 'cifar100', 'fmnist', 'pathmnist'],
                 partitions=['dir0.3', 'dir0.6', 'dir1.0', 'iid']),
}


def main():
    argv = sys.argv[1:]
    extra = []
    if '--' in argv:
        cut = argv.index('--')
        argv, extra = argv[:cut], argv[cut + 1:]

    p = argparse.ArgumentParser()
    p.add_argument('--preset', default='core', choices=list(PRESETS))
    p.add_argument('--datasets', nargs='+')
    p.add_argument('--partitions', nargs='+', choices=list(PARTITIONS))
    p.add_argument('--methods', nargs='+', default=DEFAULT_METHODS, choices=METHODS)
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    p.add_argument('--out-dir', default='./results')
    p.add_argument('--ddpm-dir', default='./ddpm')
    p.add_argument('--fid-dir', default='./fid')
    p.add_argument('--parallel', type=int, default=1, help='runs at once (each logs to logs/<run>.log)')
    p.add_argument('--shard', default='0/1', help='i/n: run only every n-th job starting at i')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args(argv)
    datasets = a.datasets or PRESETS[a.preset]['datasets']
    partitions = a.partitions or PRESETS[a.preset]['partitions']

    jobs = [(s, d, pt, m) for s in a.seeds for d in datasets for pt in partitions for m in a.methods]
    i, n = map(int, a.shard.split('/'))
    jobs = jobs[i::n]

    def done(job):
        s, d, pt, m = job
        return (Path(a.out_dir) / d / pt / m / f's{s}' / 'summary.json').exists()

    def command(job):
        s, d, pt, m = job
        part, alpha = PARTITIONS[pt]
        cmd = [sys.executable, 'run.py', '--method', m, '--dataset', d, '--partition', part,
               '--seed', str(s), '--out-dir', a.out_dir]
        if alpha is not None:
            cmd += ['--alpha', str(alpha)]
        if m.startswith('feddiffkd'):
            ckpt, fid = Path(a.ddpm_dir) / f'{d}.pt', Path(a.fid_dir) / f'{d}.json'
            if '--ddpm-ckpt' not in extra:
                if not ckpt.exists():
                    return None, f'missing {ckpt} (run train_ddpm.py --dataset {d})'
                cmd += ['--ddpm-ckpt', str(ckpt)]
            if m in ('feddiffkd', 'feddiffkd_scaffold') and '--fid-json' not in extra:
                if not fid.exists():
                    return None, f'missing {fid} (run per_class_fid.py --dataset {d})'
                cmd += ['--fid-json', str(fid)]
        return cmd + extra, None

    todo = [j for j in jobs if not done(j)]
    print(f'{len(jobs)} runs in this shard, {len(jobs) - len(todo)} finished, {len(todo)} to go')
    queue = []
    for j in todo:
        cmd, why = command(j)
        if cmd is None:
            print(f'  [skip] {"/".join(map(str, j))}: {why}')
        else:
            s, d, pt, m = j
            queue.append((f'{d}_{pt}_{m}_s{s}', cmd))
    execute(queue, a.parallel, a.dry_run)


def execute(queue, parallel=1, dry_run=False):
    """Run (tag, command) jobs, `parallel` at a time; with parallel > 1 each logs to logs/<tag>.log."""
    for k, (_, cmd) in enumerate(queue, 1):
        print(f'[{k}/{len(queue)}] ' + ' '.join(cmd[1:]))
    if dry_run or not queue:
        return
    Path('logs').mkdir(exist_ok=True)
    env = {**os.environ, 'PYTHONUNBUFFERED': '1'}  # logs/<tag>.log updates live instead of in large chunks
    queue, running, failed = list(queue), [], []
    while queue or running:
        while queue and len(running) < parallel:
            tag, cmd = queue.pop(0)
            log = open(Path('logs') / f'{tag}.log', 'a') if parallel > 1 else None
            running.append((tag, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT if log else None, env=env), log))
            print(f'[start] {tag}' + (f'  (log: logs/{tag}.log)' if log else ''), flush=True)
        time.sleep(5)
        for r in running[:]:
            tag, proc, log = r
            if proc.poll() is not None:
                running.remove(r)
                if log:
                    log.close()
                if proc.returncode != 0:
                    failed.append(tag)
                print(f'[{"done" if proc.returncode == 0 else f"FAILED ({proc.returncode})"}] {tag}', flush=True)
    if failed:
        print(f'{len(failed)} run(s) failed: {", ".join(failed)}. Check their logs; re-running the same command '
              f'resumes them from the last checkpoint.')


if __name__ == '__main__':
    main()
