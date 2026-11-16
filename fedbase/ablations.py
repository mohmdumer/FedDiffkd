"""
FedDiffKD ablation studies, shared by run_ablation.py (runs them) and analysis/ablation.py (tables, figures).

Each variant is (label, method, extra run.py arguments). A variant with no extra arguments IS the main
configuration: it is not re-run, its runs are read from results/ (the main sweep). Every other variant is
written to results_ablation/<ablation>/<slug(label)>/.
"""

import re

ABLATIONS = {
    'fid_mode': dict(
        title='Where the FID weights enter FedDiffKD',
        variants=[
            ('No FID (E2)', 'feddiffkd_nofid', []),
            ('Class sampling (E3 code)', 'feddiffkd', []),
            ('KD loss (Eq. 15)', 'feddiffkd', ['--fid-mode', 'loss']),
            ('Sampling + loss', 'feddiffkd', ['--fid-mode', 'both']),
        ]),
    'fid_weighting': dict(
        title='Sensitivity to the Eq. 14 thresholds, and a threshold-free alternative',
        variants=[
            ('No FID (E2)', 'feddiffkd_nofid', []),  # reference without weighting, read from results/
            ('lo 25, span 50 (paper)', 'feddiffkd', []),
            ('lo 15, span 50', 'feddiffkd', ['--fid-lo', '15']),
            ('lo 35, span 50', 'feddiffkd', ['--fid-lo', '35']),
            ('lo 25, span 25', 'feddiffkd', ['--fid-span', '25']),
            ('lo 25, span 100', 'feddiffkd', ['--fid-span', '100']),
            ('Relative (min FID / FID)', 'feddiffkd', ['--fid-weighting', 'relative']),
        ]),
    'ddim_steps': dict(
        title='DDIM sampling steps (FID recomputed for each step count)',
        variants=[
            ('25 steps', 'feddiffkd', ['--ddim-steps', '25']),
            ('50 steps', 'feddiffkd', ['--ddim-steps', '50']),
            ('100 steps (main)', 'feddiffkd', []),
            ('250 steps', 'feddiffkd', ['--ddim-steps', '250']),
        ]),
    'syn_source': dict(
        title='Synthetic bank vs. fresh DDIM samples every round',
        variants=[
            ('Bank, 10k images', 'feddiffkd', ['--syn-pool', '10000']),
            ('Bank, 50k images (main)', 'feddiffkd', []),
            ('Fresh samples every round', 'feddiffkd', ['--syn-pool', '0']),
        ],
        seeds=[42]),  # fresh sampling costs many times a bank run: one seed unless there is time for more
}
ABLATIONS['ddpm_source'] = dict(
    title='Where the server DDPM comes from: client domain vs. a disjoint dataset',
    variants=[
        ('CIFAR-10 DDPM (main)', 'feddiffkd_nofid', []),
        ('STL-10 DDPM, no CIFAR-10 data', 'feddiffkd_nofid', ['--ddpm-ckpt', 'ddpm/cifar10_from_stl10.pt']),
    ])
# FedDiffKD (final configuration) with a DDPM trained on a 10% public slice of the training set
ABLATIONS['public_frac'] = dict(
    title='DDPM trained on all vs. 10% of the CIFAR-10 training images',
    variants=[
        ('Full training set (main)', 'feddiffkd_final', []),
        ('10% public slice', 'feddiffkd_final', ['--ddpm-ckpt', 'ddpm/cifar10_frac10.pt']),
    ])
DEFAULT_SEEDS = [42, 43, 44]


def slug(label):
    return re.sub(r'[^a-z0-9]+', '_', label.lower()).strip('_')


def ddim_steps(args):
    """Steps a variant samples with, or None for the main setting."""
    return int(args[args.index('--ddim-steps') + 1]) if '--ddim-steps' in args else None
