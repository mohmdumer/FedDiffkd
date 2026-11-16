"""
End-to-end check of the whole pipeline at toy scale (about 5-15 minutes with a GPU).
Run it first on any new machine, and again after changing code:

    python smoke_test.py

Everything goes to _smoke/ (delete it afterwards); results/, ddpm/ and fid/ are not touched.
The numbers it produces are meaningless: it only checks that every stage runs and writes its files.
"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.chdir(Path(__file__).parent)
PY, S = sys.executable, Path('_smoke')
METHODS = ['fedavg', 'fedprox', 'scaffold', 'fednova', 'feddf', 'feddiffkd_nofid', 'feddiffkd']
TINY = ['--rounds', '4', '--num-clients', '10', '--clients-per-round', '3', '--local-epochs', '1',
        '--eval-every', '2', '--ckpt-every', '2', '--kd-iterations', '2', '--kd-batch-size', '32',
        '--proxy-size', '2000', '--partition-dir', str(S / 'partitions')]
SYN = ['--ddim-steps', '5', '--syn-pool', '300']
DIFF = ['--ddpm-ckpt', str(S / 'ddpm' / 'cifar10.pt'), '--fid-json', str(S / 'fid' / 'cifar10.json'), *SYN]


def run(cmd):
    return [PY, *map(str, cmd)]


STEPS = [
    ('train_ddpm.py (1 epoch on 2% of CIFAR-10)',
     run(['train_ddpm.py', '--dataset', 'cifar10', '--epochs', '1', '--train-frac', '0.02', '--base', '32',
          '--out-dir', S / 'ddpm']), [S / 'ddpm' / 'cifar10.pt', S / 'ddpm' / 'cifar10_samples.png']),
    ('per_class_fid.py',
     run(['per_class_fid.py', '--dataset', 'cifar10', '--ddpm-ckpt', S / 'ddpm' / 'cifar10.pt', '--ddim-steps', '5',
          '--n-gen', '40', '--max-real', '80', '--out', S / 'fid' / 'cifar10.json']),
     [S / 'fid' / 'cifar10.json', S / 'fid' / 'cifar10_samples.npz']),
    *[(f'run.py --method {m}',
       run(['run.py', '--method', m, '--dataset', 'cifar10', '--alpha', '0.6', '--seed', '42', *TINY,
            '--out-dir', S / 'results', *(DIFF if 'diffkd' in m else [])]),
       [S / 'results' / 'cifar10' / 'dir0.6' / m / 's42' / 'summary.json']) for m in METHODS],
    ('run.py --method feddiffkd, fresh DDIM samples every round',
     run(['run.py', '--method', 'feddiffkd', '--dataset', 'cifar10', '--alpha', '0.6', '--seed', '42', *TINY,
          '--out-dir', S / 'results_fresh', *DIFF, '--syn-pool', '0']),
     [S / 'results_fresh' / 'cifar10' / 'dir0.6' / 'feddiffkd' / 's42' / 'summary.json']),
    ('run_ablation.py fid_mode',
     run(['run_ablation.py', 'fid_mode', '--seeds', '42', '--main-results', S / 'results',
          '--out-root', S / 'results_ablation', '--ddpm-dir', S / 'ddpm', '--fid-dir', S / 'fid', '--', *TINY, *SYN]),
     [S / 'results_ablation' / 'fid_mode' / 'kd_loss_eq_15' / 'cifar10' / 'dir0.6' / 'feddiffkd' / 's42' /
      'summary.json']),
    ('xai.py',
     run(['xai.py', '--dataset', 'cifar10', '--partition', 'dir0.6', '--results', S / 'results',
          '--out', S / 'analysis_out', '--n-images', '100', '--steps', '4']),
     [S / 'analysis_out' / 'table_xai_cifar10_dir0.6.tex',
      S / 'analysis_out' / 'figures' / 'gradcam_cifar10_dir0.6.pdf']),
    ('analysis/aggregate.py',
     run(['analysis/aggregate.py', '--results', S / 'results', '--out', S / 'analysis_out', '--reference', 'feddiffkd']),
     [S / 'analysis_out' / 'table_final_acc.tex']),
    ('analysis/plots.py',
     run(['analysis/plots.py', '--results', S / 'results', '--out', S / 'analysis_out' / 'figures', '--focus', 'dir0.6']),
     [S / 'analysis_out' / 'figures' / 'curves_accuracy_cifar10.pdf']),
    ('analysis/plots_generative.py',
     run(['analysis/plots_generative.py', '--fid-dir', S / 'fid', '--out', S / 'analysis_out']),
     [S / 'analysis_out' / 'figures' / 'gen_samples_cifar10.pdf', S / 'analysis_out' / 'table_generative.tex']),
    ('analysis/ablation.py',
     run(['analysis/ablation.py', '--main-results', S / 'results', '--ablation-root', S / 'results_ablation',
          '--out', S / 'analysis_out']),
     [S / 'analysis_out' / 'ablation_fid_mode.tex', S / 'analysis_out' / 'figures' / 'ablation_fid_mode.pdf']),
    ('run_sweep.py --dry-run', run(['run_sweep.py', '--dry-run']), []),
]


def main():
    if S.exists():
        shutil.rmtree(S)
    t_all, ok = time.time(), True
    for name, cmd, expect in STEPS:
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        missing = [str(f) for f in expect if not Path(f).exists()]
        passed = r.returncode == 0 and not missing
        print(f'[{"PASS" if passed else "FAIL"}] {name}  ({time.time() - t0:.0f}s)', flush=True)
        if not passed:
            ok = False
            print('  command: ' + ' '.join(cmd[1:]))
            if missing:
                print('  missing: ' + ', '.join(missing))
            print('  ' + '\n  '.join((r.stdout + r.stderr).strip().splitlines()[-25:]))
            break
    print(f'\n{"ALL STEPS PASSED" if ok else "STOPPED AT THE FIRST FAILURE"} in {(time.time() - t_all) / 60:.1f} min. '
          f'Outputs (meaningless numbers) are in {S.resolve()}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
