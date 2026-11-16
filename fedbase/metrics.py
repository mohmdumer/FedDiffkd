"""Evaluation: accuracy, loss, macro P/R/F1, per-class accuracy, confusion matrix, client fairness."""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support


@torch.no_grad()
def evaluate(model, test_x, test_y, num_classes, device, amp=True, batch_size=500):
    model.eval()
    loss_sum, preds = 0.0, []
    y_all = torch.from_numpy(test_y)
    for i in range(0, len(test_y), batch_size):
        xb = test_x[i:i + batch_size].to(device, non_blocking=True)
        yb = y_all[i:i + batch_size].to(device)
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            logits = model(xb)
        loss_sum += F.cross_entropy(logits.float(), yb, reduction='sum').item()
        preds.append(logits.argmax(1).cpu())
    preds = torch.cat(preds).numpy()

    conf = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(conf, (test_y, preds), 1)
    per_class = conf.diagonal() / np.maximum(conf.sum(1), 1)
    p, r, f1, _ = precision_recall_fscore_support(test_y, preds, average='macro', zero_division=0)
    return {
        'accuracy': float((preds == test_y).mean()),
        'test_loss': loss_sum / len(test_y),
        'precision': float(p), 'recall': float(r), 'f1': float(f1),
        'balanced_acc': float(per_class.mean()),
        'per_class_acc': per_class,
        'confusion': conf,
    }


def client_accuracies(per_class_acc, class_matrix):
    """
    Accuracy each client would see on test data drawn from its *own* label
    distribution: sum_c P_k(c) * acc_c. Standard proxy for per-client performance
    in label-skew FL (no per-client test split needed). Empty clients are dropped.
    """
    counts = class_matrix.sum(1)
    keep = counts > 0
    dist = class_matrix[keep] / counts[keep, None]
    return dist @ per_class_acc


def fairness_stats(client_acc):
    return {
        'client_acc_mean': float(client_acc.mean()),
        'client_acc_std': float(client_acc.std()),
        'client_acc_min': float(client_acc.min()),
        'client_acc_p10': float(np.percentile(client_acc, 10)),
    }
