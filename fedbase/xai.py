"""
Explanation quality and reliability of trained global models (paper Sec. 3.6, extended for the revision).

GradCAM             batched Grad-CAM (Selvaraju et al. 2017) on ResNet-18's last residual block.
deletion_insertion  faithfulness (Petsiuk et al. 2018, RISE): delete / insert pixels in Grad-CAM order and track
                    the explained class's probability. A faithful map makes it fall fast (low deletion AUC) and
                    rise fast (high insertion AUC). Unlike CAM intensity, this tests whether the highlighted
                    pixels actually drive the prediction.
calibration         expected calibration error (15 bins, Guo et al. 2017), NLL and reliability-diagram bins:
                    whether higher confidence is earned.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        self._handle = layer.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        if out.requires_grad:  # forward passes under no_grad (deletion/insertion) are not explained
            self.acts = out
            out.register_hook(self._save_grad)

    def _save_grad(self, g):
        self.grads = g

    def close(self):
        self._handle.remove()

    def __call__(self, x, target=None):
        """Maps for `target` (default: the predicted class). Returns (cams (B,H,W) in [0,1], logits, target)."""
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x)
            if target is None:
                target = logits.argmax(1)
            logits.gather(1, target[:, None]).sum().backward()
        w = self.grads.mean((2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True)).detach()
        cam = F.interpolate(cam, size=x.shape[-2:], mode='bilinear', align_corners=False)[:, 0]
        lo, hi = cam.amin((1, 2), keepdim=True), cam.amax((1, 2), keepdim=True)
        return (cam - lo) / (hi - lo).clamp_min(1e-12), logits.detach(), target


def grad_cam(model, x, target=None, batch=250):
    """Grad-CAM for a whole set of images, per-image min-max normalized (as pytorch-grad-cam does)."""
    gc = GradCAM(model, model.layer4[-1])
    cams, logits, targets = [], [], []
    for i in range(0, len(x), batch):
        c, l, t = gc(x[i:i + batch], None if target is None else target[i:i + batch])
        cams.append(c)
        logits.append(l)
        targets.append(t)
    gc.close()
    return torch.cat(cams), torch.cat(logits), torch.cat(targets)


@torch.no_grad()
def deletion_insertion(model, x, cams, target, steps=16, batch=250):
    """
    Probability of `target` after deleting / inserting the top fraction of Grad-CAM pixels, for
    fractions 0, 1/steps, ..., 1. Deleted pixels become 0 (the dataset mean, after normalization);
    insertion starts from a heavily blurred copy. Returns (fractions, deletion (N, steps+1), insertion).
    """
    N, _, H, W = x.shape
    order = cams.flatten(1).argsort(1, descending=True)
    blurred = gaussian_blur(x, kernel_size=[11, 11], sigma=[5.0, 5.0])
    dele, ins = torch.empty(N, steps + 1), torch.empty(N, steps + 1)
    for i in range(0, N, batch):
        xb, ob, tb, bb = x[i:i + batch], order[i:i + batch], target[i:i + batch], blurred[i:i + batch]
        for s in range(steps + 1):
            k = round(H * W * s / steps)
            mask = torch.zeros(len(xb), H * W, device=x.device)
            mask.scatter_(1, ob[:, :k], 1.0)
            mask = mask.view(-1, 1, H, W)
            dele[i:i + len(xb), s] = F.softmax(model(xb * (1 - mask)), 1).gather(1, tb[:, None])[:, 0].cpu()
            ins[i:i + len(xb), s] = F.softmax(model(bb * (1 - mask) + xb * mask), 1).gather(1, tb[:, None])[:, 0].cpu()
    return np.linspace(0, 1, steps + 1), dele.numpy(), ins.numpy()


def auc(curves):
    """Area under each row of `curves`, sampled uniformly on [0, 1] (trapezoid rule)."""
    return ((curves[:, 1:] + curves[:, :-1]) / 2).mean(1)


@torch.no_grad()
def predict(model, x, batch=500):
    dev = next(model.parameters()).device
    return torch.cat([model(x[i:i + batch].to(dev)).float().cpu() for i in range(0, len(x), batch)])


def calibration(logits, y, n_bins=15):
    """ECE, NLL, accuracy, mean confidence, plus per-bin (confidence, accuracy, count) for reliability diagrams."""
    y = torch.as_tensor(y)
    p = F.softmax(logits, 1)
    conf, pred = p.max(1)
    correct = (pred == y).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    ece, bins = 0.0, np.full((n_bins, 3), np.nan)
    for b in range(n_bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1])
        if m.any():
            ece += m.float().mean().item() * abs(correct[m].mean().item() - conf[m].mean().item())
            bins[b] = conf[m].mean().item(), correct[m].mean().item(), m.sum().item()
    return {'accuracy': correct.mean().item(), 'ece': ece, 'nll': F.cross_entropy(logits, y).item(),
            'confidence': conf.mean().item(), 'p_true': p.gather(1, y[:, None]).mean().item()}, bins
