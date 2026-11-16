"""
Run the FedDiffKD ablations (defined in fedbase/ablations.py). Default setting: CIFAR-10, Dir(0.6), seeds 42 43 44.

    python run_ablation.py --list                          # what each ablation varies
    python run_ablation.py fid_mode --dry-run
    python run_ablation.py fid_mode fid_weighting ddim_steps --parallel 3
    python run_ablation.py syn_source                      # one seed by default: fresh sampling is slow

Variants identical to the main configuration are not re-run: analysis/ablation.py reads them from
results/, so run the main sweep (at least this dataset/partition) first. All other variants go to
results_ablation/<ablation>/<variant>/. Extra run.py arguments go after `--` and must be the same ones
the main sweep used (otherwise the comparison is not like for like; analysis/ablation.py warns).
The ddim_steps ablation needs FID at each step count first:
    python per_class_fid.py --dataset cifar10 --ddim-steps 25 --out fid/cifar10_steps25.json   (also 50, 250)
Then:  python analysis/ablation.py
"""

import argparse
import sys
from pathlib import Path

from fedbase.ablations import ABLATIONS, DEFAULT_SEEDS, ddim_steps, slug
from run_sweep import PARTITIONS, execute


def main():
    argv = sys.argv[1:]
    extra = []
    if '--' in argv:
        cut = argv.index('--')
        argv, extra = argv[:cut], argv[cut + 1:]
    p = argparse.ArgumentParser()
    p.add_argument('ablations', nargs='*', help=f'any of {", ".join(ABLATIONS)} (default: all)')
    p.add_argument('--list', action='store_true')
    p.add_argument('--dataset', default='cifar10')
    p.add_argument('--partition', default='dir0.6', choices=list(PARTITIONS))
    p.add_argument('--seeds', nargs='+', type=int, help='default: 42 43 44 (syn_source: 42)')
    p.add_argument('--main-results', default='./results')
    p.add_argument('--out-root', default='./results_ablation')
    p.add_argument('--ddpm-dir', default='./ddpm')
    p.add_argument('--fid-dir', default='./fid')
    p.add_argument('--parallel', type=int, default=1)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args(argv)

    if a.list:
        for name, abl in ABLATIONS.items():
            print(f'\n{name}: {abl["title"]}  (seeds {abl.get("seeds", DEFAULT_SEEDS)})')
            for label, method, args in abl['variants']:
                print(f'   {label:30s} {method:16s} {" ".join(args) or "(main configuration: read from results/)"}')
        return
    unknown = set(a.ablations) - set(ABLATIONS)
    if unknown:
        raise SystemExit(f'Unknown ablation(s) {sorted(unknown)}; choose from {list(ABLATIONS)}')

    part, alpha = PARTITIONS[a.partition]
    ckpt = Path(a.ddpm_dir) / f'{a.dataset}.pt'
    queue, missing_main = [], []
    for name in a.ablations or list(ABLATIONS):
        abl = ABLATIONS[name]
        for label, method, vargs in abl['variants']:
            for s in a.seeds or abl.get('seeds', DEFAULT_SEEDS):
                if not vargs:  # main configuration
                    if not (Path(a.main_results) / a.dataset / a.partition / method / f's{s}' / 'summary.json').exists():
                        missing_main.append(f'{method} s{s}')
                    continue
                out = Path(a.out_root) / name / slug(label)
                if (out / a.dataset / a.partition / method / f's{s}' / 'summary.json').exists():
                    continue
                cmd = [sys.executable, 'run.py', '--method', method, '--dataset', a.dataset, '--partition', part,
                       '--seed', str(s), '--out-dir', str(out)]
                if alpha is not None:
                    cmd += ['--alpha', str(alpha)]
                if '--ddpm-ckpt' not in extra:
                    if not ckpt.exists():
                        print(f'  [skip] {name}/{label} s{s}: missing {ckpt} (run train_ddpm.py --dataset {a.dataset})')
                        continue
                    cmd += ['--ddpm-ckpt', str(ckpt)]
                if '--ddpm-ckpt' in vargs and not Path(vargs[vargs.index('--ddpm-ckpt') + 1]).exists():
                    print(f'  [skip] {name}/{label} s{s}: missing {vargs[vargs.index("--ddpm-ckpt") + 1]} '
                          f'(python train_ddpm.py --dataset {a.dataset} --source stl10 --epochs 1200)')
                    continue
                if method == 'feddiffkd' and '--fid-json' not in extra:
                    steps = ddim_steps(vargs)
                    fid = Path(a.fid_dir) / (f'{a.dataset}_steps{steps}.json' if steps else f'{a.dataset}.json')
                    if not fid.exists():
                        how = f' --ddim-steps {steps} --out {fid.as_posix()}' if steps else ''
                        print(f'  [skip] {name}/{label} s{s}: missing {fid} '
                              f'(run per_class_fid.py --dataset {a.dataset}{how})')
                        continue
                    cmd += ['--fid-json', str(fid)]
                queue.append((f'abl_{name}_{slug(label)}_s{s}', cmd + vargs + extra))
    if missing_main:
        print(f'Note: main-configuration runs not finished yet (needed for the comparison, run them with '
              f'run_sweep.py): {", ".join(sorted(set(missing_main)))}')
    print(f'{len(queue)} ablation runs to go')
    execute(queue, a.parallel, a.dry_run)


if __name__ == '__main__':
    main()
