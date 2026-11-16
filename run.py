"""
Run ONE baseline experiment: one method x dataset x partition x seed.

Defaults follow the base paper (Najafi et al., IEEE Access 2024, FedDiff) and our own
E1 script: 100 clients, 10% participation, 5 local epochs, batch 50, lr 0.1,
1000 rounds, ResNet-18.

Examples
    python run.py --method fedavg  --dataset cifar10  --partition dir --alpha 0.3 --seed 42
    python run.py --method scaffold --dataset fmnist   --partition iid --seed 43
    python run.py --method feddf   --dataset pathmnist --partition dir --alpha 0.6
    python run.py --method feddiffkd --dataset cifar10 --alpha 0.6 \
        --ddpm-ckpt ddpm/cifar10.pt --fid-json fid/cifar10.json

Outputs go to results/<dataset>/<iid|dirA>/<method>/s<seed>/ . A run interrupted at any
point resumes from its last checkpoint when the same command is re-run; a finished run
(summary.json present) is skipped.
"""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from fedbase.algorithms import (METHODS, Aggregator, FTGGenerator, ScaffoldState, feddf_distill,
                                feddiffkd_distill, fedftg_distill, local_update, param_names, state_bytes)
from fedbase.data import load_dataset, load_proxy
from fedbase.diffusion import Generator, fid_weights
from fedbase.metrics import client_accuracies, evaluate, fairness_stats
from fedbase.models import create_resnet18
from fedbase.partition import class_matrix, get_partition, partition_tag


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--method', required=True, choices=METHODS)
    p.add_argument('--dataset', required=True, choices=['cifar10', 'cifar100', 'fmnist', 'pathmnist'])
    p.add_argument('--partition', default='dir', choices=['iid', 'dir'])
    p.add_argument('--alpha', type=float, default=0.6)
    p.add_argument('--seed', type=int, default=42)
    # federated setup (base paper)
    p.add_argument('--rounds', type=int, default=1000)
    p.add_argument('--num-clients', type=int, default=100)
    p.add_argument('--clients-per-round', type=int, default=10)
    p.add_argument('--local-epochs', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=50)
    p.add_argument('--lr', type=float, default=0.1)
    p.add_argument('--lr-decay', type=float, default=0.998)
    p.add_argument('--momentum', type=float, default=0.0)
    p.add_argument('--weight-decay', type=float, default=1e-3)
    p.add_argument('--grad-clip-norm', type=float, default=10.0)
    # method-specific
    p.add_argument('--mu', type=float, default=0.01, help='FedProx proximal coefficient')
    p.add_argument('--ctrl-dtype', default='float32', choices=['float32', 'float16'],
                   help='SCAFFOLD client control-variate storage (CPU RAM: ~4.5 GB at float32 for 100 clients)')
    p.add_argument('--proxy', default=None, help='FedDF public dataset (default: see fedbase/data.py)')
    p.add_argument('--proxy-size', type=int, default=None, help='Subsample the FedDF proxy set')
    p.add_argument('--kd-iterations', type=int, default=10)
    p.add_argument('--kd-inner-steps', type=int, default=5)
    p.add_argument('--kd-batch-size', type=int, default=256, help='Lower to 128 on a 4 GB GPU if you hit OOM')
    p.add_argument('--kd-lr', type=float, default=0.01)
    p.add_argument('--kd-temperature', type=float, default=3.0)
    # FedDiffKD (KD budget above is shared with FedDF)
    p.add_argument('--ddpm-ckpt', default=None, help='default: ddpm/<dataset>.pt')
    p.add_argument('--legacy-sampler', default=None,
                   help='original ddim_sampler.py, needed only for the original CIFAR-10 DDPM checkpoint')
    p.add_argument('--ddim-steps', type=int, default=None,
                   help='default 100 (E2/E3), 250 for feddiffkd_final (the ddim_steps ablation)')
    p.add_argument('--fid-json', default=None, help='per-class FID from per_class_fid.py; default: fid/<dataset>.json')
    p.add_argument('--fid-mode', default='sample', choices=['sample', 'loss', 'both'],
                   help='sample = original E3 code; loss = paper Eq. 15 (see fedbase/algorithms.py)')
    p.add_argument('--fid-weighting', default='linear', choices=['linear', 'relative'],
                   help='linear = paper Eq. 14 with --fid-lo/--fid-span; relative = min FID / FID_c (no thresholds)')
    p.add_argument('--fid-lo', type=float, default=25.0, help='Eq. 14: FID at/below which w_c = 1')
    p.add_argument('--fid-span', type=float, default=50.0, help='Eq. 14: w_c falls linearly over this FID range')
    p.add_argument('--fid-floor', type=float, default=0.1)
    p.add_argument('--syn-pool', type=int, default=50000,
                   help='size of the synthetic bank (total images, split evenly over classes) generated once per '
                        'seed and reused every round; 0 = fresh DDIM samples every round, as in E2/E3 (slow)')
    # early stopping (OFF by default: the base paper runs every method for the full 1000 rounds)
    p.add_argument('--early-stop-patience', type=int, default=0,
                   help='stop after this many rounds without improvement; 0 = off')
    p.add_argument('--early-stop-monitor', default='train_loss', choices=['train_loss', 'test_acc'],
                   help='train_loss = global-model loss on the fixed train subset (no test data used); '
                        'test_acc = test accuracy (selection on test data: report it as such)')
    p.add_argument('--early-stop-min-delta', type=float, default=1e-3,
                   help='smallest change that counts as an improvement')
    p.add_argument('--early-stop-min-rounds', type=int, default=200,
                   help='never stop before this round (lr decay makes early plateaus misleading)')
    # bookkeeping
    p.add_argument('--eval-every', type=int, default=5)
    p.add_argument('--ckpt-every', type=int, default=10)
    p.add_argument('--no-amp', action='store_true', help='Disable fp16 mixed precision')
    p.add_argument('--data-root', default='./data')
    p.add_argument('--out-dir', default='./results')
    p.add_argument('--partition-dir', default='./partitions')
    a = p.parse_args(argv)
    if a.ddim_steps is None:
        a.ddim_steps = 250 if a.method == 'feddiffkd_final' else 100
    return a


def run_dir(args):
    return Path(args.out_dir) / args.dataset / partition_tag(args.partition, args.alpha) / args.method / f's{args.seed}'


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main(argv=None):
    args = parse_args(argv)
    out = run_dir(args)
    if (out / 'summary.json').exists():
        print(f'[skip] already finished: {out}')
        return
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = device.type == 'cuda' and not args.no_amp
    torch.backends.cudnn.benchmark = True
    set_seed(args.seed)
    cfg = SimpleNamespace(**vars(args))

    # ── data & partition ────────────────────────────────────────────────────
    tr_x, tr_y, te_x, te_y, meta = load_dataset(args.dataset, args.data_root)
    K = meta['num_classes']
    idx = get_partition(tr_y, args.num_clients, args.partition, args.alpha, args.seed,
                        args.dataset, args.partition_dir)
    cmat = class_matrix(idx, tr_y, args.num_clients, K)
    np.save(out / 'partition_matrix.npy', cmat)
    sizes = cmat.sum(1)
    tr_y_t = torch.from_numpy(tr_y)
    # client data lives on the GPU only while that client trains
    client_x = {c: tr_x[idx[c]] for c in range(args.num_clients)}
    client_y = {c: tr_y_t[idx[c]] for c in range(args.num_clients)}
    # fixed 10k training subset (same for every method/seed) to track the global model's train accuracy
    sub = np.random.default_rng(0).choice(len(tr_y), min(10000, len(tr_y)), replace=False)
    trs_x, trs_y = tr_x[torch.from_numpy(sub)], tr_y[sub]
    proxy_x = load_proxy(meta, args.data_root, args.proxy, args.proxy_size, args.seed) if args.method == 'feddf' else None
    diffkd = args.method.startswith('feddiffkd')
    gen, fid_w, pool_s = None, None, 0.0
    if diffkd:
        args.ddpm_ckpt = args.ddpm_ckpt or f'ddpm/{args.dataset}.pt'
        if args.method in ('feddiffkd', 'feddiffkd_scaffold'):  # read FID first: fail fast, before any generation
            args.fid_json = args.fid_json or f'fid/{args.dataset}.json'
            scores = {int(k): v for k, v in json.loads(Path(args.fid_json).read_text())['fid_scores'].items()}
            fid_w = fid_weights(scores, K, args.fid_lo, args.fid_span, args.fid_floor, args.fid_weighting)
            print('FID weights:', np.round(fid_w, 3).tolist())
            if np.ptp(fid_w) < 1e-6:
                print('[warning] all FID weights are equal, so FID weighting changes nothing in this run '
                      '(feddiffkd == feddiffkd_nofid). Consider --fid-weighting relative.')
        gen = Generator(args.ddpm_ckpt, meta, device, args.ddim_steps, args.legacy_sampler)
        if args.syn_pool > 0:  # one bank per seed, shared by every method/partition with that seed
            ck = Path(args.ddpm_ckpt)
            pool_path = ck.with_name(f'{ck.stem}_pool_n{args.syn_pool}_steps{args.ddim_steps}_s{args.seed}.pt')
            if pool_path.exists() and pool_path.stat().st_mtime < ck.stat().st_mtime:  # bank of an older DDPM
                stale = pool_path.with_suffix(f'.stale{int(pool_path.stat().st_mtime)}.pt')
                print(f'[pool] {pool_path.name} predates {ck.name}; moved to {stale.name}, rebuilding')
                pool_path.rename(stale)
            pool_s = gen.build_pool(args.syn_pool, pool_path, seed=args.seed)

    # ── models & method state ───────────────────────────────────────────────
    global_model = create_resnet18(K, meta['channels']).to(device)
    local_model = create_resnet18(K, meta['channels']).to(device)
    pnames = param_names(global_model)
    model_mb = state_bytes(global_model) / 2 ** 20
    scaffold = ScaffoldState(global_model, args.num_clients, device, getattr(torch, args.ctrl_dtype)) \
        if args.method in ('scaffold', 'feddiffkd_scaffold') else None
    teachers = [create_resnet18(K, meta['channels']).to(device) for _ in range(args.clients_per_round)] \
        if args.method in ('feddf', 'fedftg') or diffkd else None
    ftg_gen, ftg_opt = None, None
    if args.method == 'fedftg':  # generator persists across rounds; same seed -> same initial generator
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(args.seed + 3)
            ftg_gen = FTGGenerator(K, meta['channels'], meta['size'], meta['mean'], meta['std']).to(device)
        ftg_opt = torch.optim.Adam(ftg_gen.parameters(), lr=1e-3, betas=(0.5, 0.999))
    copies_per_direction = 2 if scaffold else 1  # SCAFFOLD also ships control variates

    client_rng = np.random.default_rng(args.seed + 1)  # same client sequence for every method
    kd_rng = np.random.default_rng(args.seed + 2)
    history, per_class_hist = [], []
    start_round, best_acc, comm_mb, wall, gen_total = 0, 0.0, 0.0, 0.0, 0.0
    es_best, es_wait, stopped_round = None, 0, None  # early-stopping state

    ckpt_path = out / 'latest.pt'
    if ckpt_path.exists() and scaffold and not (out / 'scaffold_ctrl.pt').exists():
        print('[restart] SCAFFOLD checkpoint has no control variates (scaffold_ctrl.pt); starting from round 0')
        ckpt_path.unlink()
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        global_model.load_state_dict(ck['model'])
        start_round, best_acc, comm_mb, wall = ck['round'] + 1, ck['best_acc'], ck['comm_mb'], ck['wall']
        gen_total = ck.get('gen_total', 0.0)
        history, per_class_hist = ck['history'], ck['per_class_hist']
        client_rng.bit_generator.state = ck['client_rng']
        kd_rng.bit_generator.state = ck['kd_rng']
        torch.set_rng_state(ck['torch_rng'].cpu())  # map_location moved it to the GPU; RNG state must be CPU
        es_best, es_wait = ck.get('es_best'), ck.get('es_wait', 0)
        if scaffold:
            scaffold.load(torch.load(out / 'scaffold_ctrl.pt', weights_only=False))
        if ftg_gen is not None and 'ftg_gen' in ck:
            ftg_gen.load_state_dict(ck['ftg_gen'])
            ftg_opt.load_state_dict(ck['ftg_opt'])
        print(f'[resume] {out} from round {start_round}')

    with open(out / 'config.json', 'w') as f:
        json.dump({**vars(args), 'amp': amp, 'fid_weights': None if fid_w is None else fid_w.tolist(), 'num_classes': K, 'model_mb': model_mb,
                   'param_count': sum(p.numel() for p in global_model.parameters()),
                   'device': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}, f, indent=2)

    print(f'== {args.method} | {args.dataset} | {partition_tag(args.partition, args.alpha)} | seed {args.seed} '
          f'| {args.rounds} rounds | amp={amp}')

    # ── training ─────────────────────────────────────────────────────────────
    for rnd in range(start_round, args.rounds):
        t0 = time.time()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        lr = args.lr * args.lr_decay ** rnd
        selected = client_rng.choice(args.num_clients, args.clients_per_round, replace=False).tolist()
        active = [c for c in selected if sizes[c] > 0]
        weights = sizes[active] / sizes[active].sum()

        g_state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}
        g_params = [g_state[n].float() for n in pnames] if args.method == 'fedprox' else None
        agg = Aggregator(g_state, pnames, nova=args.method == 'fednova')
        if scaffold:
            scaffold.begin_round()
        tr_loss, tr_correct, tr_seen = 0.0, 0, 0

        for i, cid in enumerate(active):
            local_model.load_state_dict(g_state)
            x, y = client_x[cid].to(device, non_blocking=True), client_y[cid].to(device, non_blocking=True)
            c_loc = scaffold.client_ctrl(cid) if scaffold else None
            steps, l_loss, l_corr, l_seen = local_update(
                local_model, x, y, lr, cfg, amp, mu=args.mu if args.method == 'fedprox' else 0.0,
                global_params=g_params, c_global=scaffold.c_global if scaffold else None, c_local=c_loc)
            tr_loss, tr_correct, tr_seen = tr_loss + l_loss, tr_correct + l_corr, tr_seen + l_seen
            l_state = local_model.state_dict()
            agg.add(l_state, float(weights[i]), steps)
            if scaffold:
                scaffold.update_client(cid, c_loc, g_state, l_state, steps, lr)
            if teachers is not None:
                teachers[i].load_state_dict(l_state)
            del x, y

        global_model.load_state_dict(agg.result())
        if scaffold:
            scaffold.end_round()
        kd_loss, gen_time = None, 0.0
        if args.method == 'feddf':
            kd_loss = feddf_distill(global_model, teachers[:len(active)], proxy_x, cfg, amp, kd_rng, device)
        elif args.method == 'fedftg':
            kd_loss, gen_time = fedftg_distill(global_model, teachers[:len(active)], cmat[active], ftg_gen, ftg_opt,
                                               cfg, amp, kd_rng, device)
            gen_total += gen_time
        elif diffkd:
            kd_loss, gen_time = feddiffkd_distill(global_model, teachers[:len(active)], cmat[active], gen, cfg, amp,
                                                  kd_rng, device, fid_w, args.fid_mode)
            gen_total += gen_time

        comm_mb += 2 * len(active) * model_mb * copies_per_direction  # download + upload
        round_time = time.time() - t0
        wall += round_time

        if rnd % args.eval_every == 0 or rnd == args.rounds - 1:
            m = evaluate(global_model, te_x, te_y, K, device, amp)
            g_tr = evaluate(global_model, trs_x, trs_y, K, device, amp)  # global model on a fixed train subset
            fair = fairness_stats(client_accuracies(m['per_class_acc'], cmat))
            best_acc = max(best_acc, m['accuracy'])
            history.append({
                'round': rnd, 'lr': lr,
                'local_train_loss': tr_loss / max(tr_seen, 1), 'local_train_acc': tr_correct / max(tr_seen, 1),
                'global_train_loss': g_tr['test_loss'], 'global_train_acc': g_tr['accuracy'],
                **{k: m[k] for k in ('accuracy', 'test_loss', 'precision', 'recall', 'f1', 'balanced_acc')},
                **fair, 'kd_loss': kd_loss, 'gen_time_s': gen_time, 'comm_mb': comm_mb, 'round_time_s': round_time, 'wall_time_s': wall,
                'gpu_mem_mb': torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == 'cuda' else 0.0,
            })
            per_class_hist.append(m['per_class_acc'])
            pd.DataFrame(history).to_csv(out / 'history.csv', index=False)  # live: open it any time
            eta_h = wall / (rnd + 1) * (args.rounds - rnd - 1) / 3600
            print(f'  [{args.method} s{args.seed}] round {rnd + 1:4d}/{args.rounds} | test acc {m["accuracy"]:.4f} '
                  f'(best {best_acc:.4f}) | F1 {m["f1"]:.4f} | loss {m["test_loss"]:.3f} | '
                  f'worst-10% client {fair["client_acc_p10"]:.3f} | train acc local {tr_correct / max(tr_seen, 1):.3f} '
                  f'global {g_tr["accuracy"]:.3f}' + (f' | KD loss {kd_loss:.4f}' if kd_loss is not None else '') +
                  f' | {round_time:.1f}s/round | ETA {eta_h:.1f}h', flush=True)

            if args.early_stop_patience > 0:
                # score: higher is better for both monitors
                score = -g_tr['test_loss'] if args.early_stop_monitor == 'train_loss' else m['accuracy']
                if es_best is None or score > es_best + args.early_stop_min_delta:
                    es_best, es_wait = score, 0
                else:
                    es_wait += args.eval_every
                if es_wait >= args.early_stop_patience and rnd >= args.early_stop_min_rounds:
                    stopped_round = rnd
                    print(f'[early stop] round {rnd}: no {args.early_stop_monitor} improvement '
                          f'> {args.early_stop_min_delta} for {es_wait} rounds')

        if rnd % args.ckpt_every == 0 or rnd == args.rounds - 1:
            torch.save({'model': global_model.state_dict(), 'round': rnd, 'best_acc': best_acc,
                        'comm_mb': comm_mb, 'wall': wall, 'gen_total': gen_total,
                        'history': history, 'per_class_hist': per_class_hist,
                        'client_rng': client_rng.bit_generator.state, 'kd_rng': kd_rng.bit_generator.state,
                        'torch_rng': torch.get_rng_state(), 'es_best': es_best, 'es_wait': es_wait,
                        **({'ftg_gen': ftg_gen.state_dict(), 'ftg_opt': ftg_opt.state_dict()} if ftg_gen else {})},
                       ckpt_path)
            if scaffold:
                torch.save(scaffold.state(), out / 'scaffold_ctrl.pt')
        if stopped_round is not None:
            break

    # ── final artifacts ──────────────────────────────────────────────────────
    final = evaluate(global_model, te_x, te_y, K, device, amp)
    client_acc = client_accuracies(final['per_class_acc'], cmat)
    np.save(out / 'final_confusion.npy', final['confusion'])
    np.save(out / 'final_client_acc.npy', client_acc)
    np.save(out / 'per_class_history.npy', np.stack(per_class_hist))
    torch.save(global_model.state_dict(), out / 'final_model.pt')
    hist = pd.DataFrame(history)
    hist.to_csv(out / 'history.csv', index=False)

    last_round = int(hist['round'].max())
    last = hist[hist['round'] >= last_round - 49]  # "final" = mean over the last 50 rounds actually trained
    summary = {
        'method': args.method, 'dataset': args.dataset, 'partition': partition_tag(args.partition, args.alpha),
        'seed': args.seed, 'rounds': args.rounds, 'last_round': last_round,
        'early_stopped': stopped_round is not None,
        'early_stop': {k: getattr(args, f'early_stop_{k}') for k in ('patience', 'monitor', 'min_delta', 'min_rounds')},
        'best_acc': float(hist.accuracy.max()), 'best_round': int(hist.loc[hist.accuracy.idxmax(), 'round']),
        'final_acc': float(last.accuracy.mean()), 'final_acc_std_last10': float(last.accuracy.std()),
        'final_f1': float(last.f1.mean()), 'final_loss': float(last.test_loss.mean()),
        'final_balanced_acc': float(last.balanced_acc.mean()),
        **{f'final_{k}': v for k, v in fairness_stats(client_acc).items()},
        'comm_total_gb': comm_mb / 1024, 'wall_time_h': wall / 3600,
        'peak_gpu_mem_mb': float(hist.gpu_mem_mb.max()),
        # FedDiffKD cost split: per-round DDIM sampling (fresh mode) and the one-time synthetic bank
        'gen_time_h': gen_total / 3600, 'syn_pool_build_h': pool_s / 3600,
    }
    with open(out / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    ckpt_path.unlink(missing_ok=True)
    (out / 'scaffold_ctrl.pt').unlink(missing_ok=True)
    print(f'[done] {out}  best={summary["best_acc"]:.4f} final={summary["final_acc"]:.4f} '
          f'time={summary["wall_time_h"]:.2f}h')


if __name__ == '__main__':
    main()
