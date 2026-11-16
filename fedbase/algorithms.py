"""
Local training, aggregation and server-side steps for the five baselines.

  FedAvg   McMahan et al., AISTATS 2017
  FedProx  Li et al., MLSys 2020         local loss + (mu/2)||w - w_g||^2
  SCAFFOLD Karimireddy et al., ICML 2020 control variates, option II update
  FedNova  Wang et al., NeurIPS 2020     normalized averaging by local step count
  FedDF    Lin et al., NeurIPS 2020      FedAvg + ensemble distillation on unlabeled public data
  FedDiffKD (ours)                       FedAvg + class-weighted ensemble distillation on DDPM
                                         samples, with (feddiffkd) or without (feddiffkd_nofid) FID weighting

All methods share the same local SGD (lr, decay, weight decay, clipping, batch size,
local epochs) so that the only difference between them is the algorithm itself.
Model state lives on the GPU; only SCAFFOLD's per-client control variates are kept
on the CPU (100 clients x 11M params would not fit in 4 GB of VRAM).
"""

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

METHODS = ('fedavg', 'fedprox', 'scaffold', 'fednova', 'feddf', 'feddiffkd', 'feddiffkd_nofid',
           'feddiffkd_scaffold',  # SCAFFOLD local training + FedDiffKD server KD (with FID), like FedDiff
           'feddiffkd_final',     # final configuration chosen by the ablations: no FID weighting, 250 DDIM steps
           'fedftg')              # Zhang et al., CVPR 2022: data-free generator trained at the server every round


def param_names(model):
    return [n for n, _ in model.named_parameters()]


def state_bytes(model):
    """Bytes sent when one model copy is transmitted (float32 parameters + BN buffers)."""
    return sum(v.numel() * 4 for v in model.state_dict().values() if v.dtype.is_floating_point)


# ═══════════════════════════════════════════════════════════════════════════
# LOCAL TRAINING
# ═══════════════════════════════════════════════════════════════════════════

def local_update(model, x, y, lr, cfg, amp, mu=0.0, global_params=None, c_global=None, c_local=None):
    """
    Run cfg.local_epochs of SGD on one client's (GPU-resident) data.

    mu > 0           -> FedProx proximal term against global_params
    c_global/c_local -> SCAFFOLD gradient correction g + c - c_i
    Returns (steps, train_loss_sum, train_correct, samples_seen); steps = tau_k for
    FedNova/SCAFFOLD, the rest give local training loss/accuracy over all local epochs.
    """
    model.train()
    params = list(model.parameters())
    opt = optim.SGD(params, lr=lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    n = len(y)
    steps, loss_sum, correct = 0, 0.0, 0
    for _ in range(cfg.local_epochs):
        perm = torch.randperm(n, device=x.device)
        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                logits = model(x[idx])
                loss = F.cross_entropy(logits, y[idx])
            loss_sum += loss.item() * len(idx)
            correct += (logits.argmax(1) == y[idx]).sum().item()
            if mu > 0:
                prox = sum(((p.float() - g) ** 2).sum() for p, g in zip(params, global_params))
                loss = loss + 0.5 * mu * prox
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if c_global is not None:
                for p, cg, cl in zip(params, c_global, c_local):
                    if p.grad is not None:
                        p.grad.add_(cg - cl)
            nn.utils.clip_grad_norm_(params, cfg.grad_clip_norm)
            scaler.step(opt)
            scaler.update()
            steps += 1
    return steps, loss_sum, correct, n * cfg.local_epochs


# ═══════════════════════════════════════════════════════════════════════════
# AGGREGATION
# ═══════════════════════════════════════════════════════════════════════════

class Aggregator:
    """
    Streaming aggregation, so client states never need to be held all at once.

    FedAvg-style (fedavg/fedprox/scaffold/feddf): w = sum_k p_k w_k
    FedNova: w = w_g - tau_eff * sum_k p_k (w_g - w_k) / tau_k   for parameters,
             with tau_eff = sum_k p_k tau_k; BN buffers are plain weighted averages.
    """

    def __init__(self, global_state, pnames, nova=False):
        self.g = global_state
        self.pnames = set(pnames)
        self.nova = nova
        self.acc = {k: torch.zeros_like(v) for k, v in global_state.items() if v.dtype.is_floating_point}
        self.tau_eff = 0.0

    def add(self, local_state, p, steps):
        for k in self.acc:
            if self.nova and k in self.pnames:
                self.acc[k] += p * (self.g[k] - local_state[k]) / max(steps, 1)
            else:
                self.acc[k] += p * local_state[k]
        self.tau_eff += p * steps

    def result(self):
        out = {}
        for k, v in self.g.items():
            if k not in self.acc:
                out[k] = v.clone()  # num_batches_tracked
            elif self.nova and k in self.pnames:
                out[k] = self.g[k] - self.tau_eff * self.acc[k]
            else:
                out[k] = self.acc[k]
        return out


# ═══════════════════════════════════════════════════════════════════════════
# SCAFFOLD CONTROL VARIATES
# ═══════════════════════════════════════════════════════════════════════════

class ScaffoldState:
    def __init__(self, model, n_clients, device, ctrl_dtype=torch.float32):
        self.pnames = param_names(model)
        shapes = [p.shape for p in model.parameters()]
        self.c_global = [torch.zeros(s, device=device) for s in shapes]
        self.c_local = {}  # cid -> list of CPU tensors (lazy: zeros until first participation)
        self.shapes = shapes
        self.n_clients = n_clients
        self.device = device
        self.dtype = ctrl_dtype
        self.delta_sum = None

    def begin_round(self):
        self.delta_sum = [torch.zeros_like(c) for c in self.c_global]

    def client_ctrl(self, cid):
        if cid not in self.c_local:
            return [torch.zeros(s, device=self.device) for s in self.shapes]
        return [c.to(self.device, torch.float32) for c in self.c_local[cid]]

    def update_client(self, cid, c_old, global_state, local_state, steps, lr):
        """Option II of the paper: c_i+ = c_i - c + (x - y_i) / (K * lr)."""
        coef = 1.0 / (max(steps, 1) * lr)
        new = []
        for i, n in enumerate(self.pnames):
            c_new = c_old[i] - self.c_global[i] + coef * (global_state[n] - local_state[n])
            self.delta_sum[i] += c_new - c_old[i]
            new.append(c_new.to('cpu', self.dtype))
        self.c_local[cid] = new

    def end_round(self):
        # c <- c + (|S|/N) * mean_k(delta c_k) = c + sum_k(delta c_k) / N
        for c, d in zip(self.c_global, self.delta_sum):
            c += d / self.n_clients
        self.delta_sum = None

    def state(self):
        return {'c_global': [c.cpu() for c in self.c_global], 'c_local': self.c_local}

    def load(self, st):
        self.c_global = [c.to(self.device) for c in st['c_global']]
        self.c_local = st['c_local']


# ═══════════════════════════════════════════════════════════════════════════
# FedDF SERVER DISTILLATION
# ═══════════════════════════════════════════════════════════════════════════

def feddf_distill(student, teachers, proxy_x, cfg, amp, rng, device):
    """
    Ensemble distillation: teachers' averaged logits on unlabeled proxy images
    are the soft targets. The budget (iterations x inner steps x batch, temperature,
    optimizer) is set to match FedDiffKD's KD phase, so FedDF vs FedDiffKD isolates
    the data source: real public proxy vs. diffusion-generated samples.
    """
    for t in teachers:
        t.eval()
    student.train()
    opt = optim.SGD(student.parameters(), lr=cfg.kd_lr, momentum=0.9, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    T = cfg.kd_temperature
    losses = []
    for _ in range(cfg.kd_iterations):
        idx = torch.from_numpy(rng.choice(len(proxy_x), cfg.kd_batch_size, replace=False))
        xb = proxy_x[idx].to(device, non_blocking=True)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            logits = torch.stack([t(xb).float() for t in teachers]).mean(0)
        target = F.softmax(logits / T, dim=1)
        for _ in range(cfg.kd_inner_steps):
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                s_logits = student(xb)
            loss = F.kl_div(F.log_softmax(s_logits.float() / T, dim=1), target, reduction='batchmean') * T * T
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(student.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
        losses.append(loss.item())
    student.eval()
    return float(np.mean(losses))


# ═══════════════════════════════════════════════════════════════════════════
# FedFTG SERVER FINE-TUNING (data-free, generator trained every round)
# ═══════════════════════════════════════════════════════════════════════════

class FTGGenerator(nn.Module):
    """Class-conditional DCGAN-style generator: (z, y) -> image normalized like the task's data."""

    def __init__(self, num_classes, channels, size, mean, std, z_dim=100, base=128):
        super().__init__()
        self.z_dim, self.s = z_dim, size // 4
        self.emb = nn.Embedding(num_classes, z_dim)
        self.fc = nn.Linear(z_dim, base * self.s * self.s)
        self.net = nn.Sequential(
            nn.BatchNorm2d(base), nn.Upsample(scale_factor=2),
            nn.Conv2d(base, base, 3, padding=1), nn.BatchNorm2d(base), nn.LeakyReLU(0.2),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(base, base // 2, 3, padding=1), nn.BatchNorm2d(base // 2), nn.LeakyReLU(0.2),
            nn.Conv2d(base // 2, channels, 3, padding=1), nn.Tanh())
        self.register_buffer('mean', torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, -1, 1, 1))

    def forward(self, z, y):
        h = self.fc(z * self.emb(y)).view(len(z), -1, self.s, self.s)
        x = (self.net(h) + 1) / 2  # [0, 1]
        return (x - self.mean) / self.std


def fedftg_distill(student, teachers, counts, gen, gen_opt, cfg, amp, rng, device, beta_adv=1.0, lam_div=1.0):
    """
    FedFTG (Zhang et al., CVPR 2022), reproduced with FedDiffKD's distillation budget so that the two differ
    only in where the transfer images come from (a generator trained adversarially every round vs. a frozen,
    pretrained diffusion model). Per iteration:
      generator step: fidelity (teachers classify G(z, y) as y) - beta_adv * student/teacher disagreement
                      (hard samples) + lam_div * diversity loss
      J student steps: KL(class-weighted teacher ensemble || student) on the generated batch
    Customized label sampling and the class-level teacher ensemble follow the paper and are the same as
    FedDiffKD's (labels drawn by the participants' class counts, teachers weighted per class).
    The generator persists across rounds. Returns (mean KD loss, seconds spent on the generator).
    """
    for t in teachers:
        t.eval()
    opt = optim.SGD(student.parameters(), lr=cfg.kd_lr, momentum=0.9, weight_decay=1e-4)
    T = cfg.kd_temperature
    total = counts.sum(0).astype(np.float64) + 1e-8
    cls_wt = torch.from_numpy((counts / total).T).float().to(device)  # (K, n_teachers)
    p_lab = total / total.sum()
    losses, gen_time = [], 0.0

    def teacher_logits(x, y):  # class-weighted ensemble in logit space (differentiable w.r.t. x)
        lg = torch.stack([t(x) for t in teachers], 1)  # (B, n, K)
        return (lg * cls_wt[y].unsqueeze(2)).sum(1)

    for _ in range(cfg.kd_iterations):
        y = torch.from_numpy(rng.choice(len(total), cfg.kd_batch_size, p=p_lab)).to(device)
        # ---- generator step
        t0 = time.time()
        gen.train()
        student.eval()
        z = torch.randn(len(y), gen.z_dim, device=device)
        for t in teachers:
            t.requires_grad_(False)  # only the generator needs gradients; halves the backward memory
        student.requires_grad_(False)
        # bf16: fp32 activations of 10 teachers overflow a 12 GB GPU and spill into system RAM
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            x = gen(z, y)
            t_lg = teacher_logits(x, y).float()
            s_lg = student(x).float()
        fidelity = F.cross_entropy(t_lg, y)
        adv = F.kl_div(F.log_softmax(s_lg / T, 1), F.softmax(t_lg / T, 1), reduction='batchmean')
        x = x.float()
        dx = (x.flatten(1).unsqueeze(1) - x.flatten(1).unsqueeze(0)).abs().mean(2)
        dz = (z.unsqueeze(1) - z.unsqueeze(0)).abs().mean(2)
        div = torch.exp(-(dx * dz).mean())  # small when different noise gives different images
        g_loss = fidelity - beta_adv * adv + lam_div * div
        gen_opt.zero_grad(set_to_none=True)
        g_loss.backward()
        gen_opt.step()
        student.requires_grad_(True)
        gen_time += time.time() - t0
        # ---- student steps on the (fixed) generated batch
        gen.eval()
        with torch.no_grad():
            xb = gen(z, y)
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                target = F.softmax(teacher_logits(xb, y).float() / T, 1)
        student.train()
        scaler = torch.amp.GradScaler('cuda', enabled=amp)
        for _ in range(cfg.kd_inner_steps):
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                s_logits = student(xb)
            loss = F.kl_div(F.log_softmax(s_logits.float() / T, 1), target, reduction='batchmean') * T * T
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(student.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
        losses.append(loss.item())
    student.eval()
    return float(np.mean(losses)), gen_time


# ═══════════════════════════════════════════════════════════════════════════
# FedDiffKD SERVER DISTILLATION
# ═══════════════════════════════════════════════════════════════════════════

def feddiffkd_distill(student, teachers, counts, gen, cfg, amp, rng, device, fid_w=None, fid_mode='sample'):
    """
    Port of methodology/fl_common.server_knowledge_distillation, with the same budget and
    optimizer as feddf_distill so FedDF vs FedDiffKD differs only in the data source.

    counts  (n_teachers, K) class counts of the participating clients
    fid_w   (K,) per-class FID quality weights, or None for FedDiffKD w/o FID (E2)
    fid_mode
      'sample'  FID scales how often each class is generated. This is exactly what the
                original E3 code does: its extra per-row scaling of the teacher ensemble is
                followed by row renormalization, so it cancels out.
      'loss'    Paper Eq. 15: classes sampled by data volume, each sample's KL term weighted by w_c.
      'both'    both of the above.
    Returns (mean KD loss, seconds spent generating).
    """
    for t in teachers:
        t.eval()
    student.train()
    opt = optim.SGD(student.parameters(), lr=cfg.kd_lr, momentum=0.9, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    T = cfg.kd_temperature
    total = counts.sum(0).astype(np.float64) + 1e-8
    cls_wt = torch.from_numpy((counts / total).T).float().to(device)  # (K, n_teachers)
    gen_p = total * (fid_w if fid_w is not None and fid_mode in ('sample', 'both') else 1.0)
    if getattr(gen, 'available', None) is not None:  # never request classes the generator cannot produce
        mask = np.zeros(len(gen_p))
        mask[gen.available] = 1.0
        gen_p = gen_p * mask
    gen_p = gen_p / gen_p.sum()
    loss_w = torch.from_numpy(fid_w).float().to(device) if fid_w is not None and fid_mode in ('loss', 'both') else None
    losses, gen_time = [], 0.0
    for _ in range(cfg.kd_iterations):
        labels = rng.choice(len(total), cfg.kd_batch_size, p=gen_p)
        t0 = time.time()
        xb = gen.sample(labels, rng)
        gen_time += time.time() - t0
        y = torch.from_numpy(labels).to(device)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            probs = torch.stack([F.softmax(t(xb).float() / T, dim=1) for t in teachers], 1)  # (B, n, K)
        target = (probs * cls_wt[y].unsqueeze(2)).sum(1)  # class-weighted ensemble, Eq. 12
        target = target / target.sum(1, keepdim=True).clamp_min(1e-8)
        w = loss_w[y] if loss_w is not None else None
        for _ in range(cfg.kd_inner_steps):
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                s_logits = student(xb)
            kl = F.kl_div(F.log_softmax(s_logits.float() / T, dim=1), target, reduction='none').sum(1)
            loss = (kl * w).mean() if w is not None else kl.mean()
            loss = loss * T * T
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(student.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
        losses.append(loss.item())
    student.eval()
    return float(np.mean(losses)), gen_time
