"""Sequential TIL training. Example: python train_splitmnist.py --limit 1"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from base import Evaluator, Problem
from base.evaluator import compute_cl_metrics
from search_spaces import SS_201
from utils.general_utils import set_seed


def continual_metrics(matrix):
    """R[i,j] is test accuracy on task j after stage i, including future tasks."""
    r = np.asarray(matrix, dtype=float)
    if r.ndim != 2 or len(r) < 2 or r.shape[1] != len(r):
        raise ValueError("Expected square accuracy matrix with at least two tasks")
    scores = compute_cl_metrics([row[:i + 1] for i, row in enumerate(r)])
    return dict(Accuracy_matrix=r.tolist(), **{
        key: np.asarray(value).tolist() for key, value in scores.items()
    })


def representation_metrics(features):
    """Entropy rank of uncentered pooled features, normalized as in Evaluator."""
    h = features.detach().flatten(1).double().cpu()
    s = torch.linalg.svdvals(h)
    positive = s[s > 0]
    p = positive / positive.sum()
    rank = float(torch.exp(-p.dot(p.log()))) if p.numel() else 0.0
    return dict(ER=rank, normalized_ER=rank / min(h.shape),
                Singular_values=s.tolist(), Feature_dim=h.size(1), samples=h.size(0),
                Dead_neuron_ratio=float((h == 0).all(dim=0).double().mean()))


def gradient_metrics(gradients):
    """Use unordered pairs only. A zero gradient has cosine zero by convention."""
    g = torch.stack(gradients).double()
    norms = g.norm(dim=1)
    unit = g / norms.masked_fill(norms == 0, 1)[:, None]
    matrix = (unit @ unit.T).clamp(-1, 1)
    pairs = matrix[torch.triu(torch.ones_like(matrix, dtype=torch.bool), diagonal=1)]
    return dict(GC_matrix=matrix.tolist(), Gradient_norm_per_task=norms.tolist(),
                b_GC=float(pairs.mean()), GC_std=float(pairs.std(unbiased=False)),
                GC_min=float(pairs.min()), Conflict_ratio=float((pairs < 0).double().mean()))


def measure_stage(model, problem, probes, final):
    """One fixed validation batch per seen task. Differentiate only at final stage."""
    model.eval()
    heads = set(model.last.parameters())
    params = [p for p in model.parameters() if p.requires_grad and p not in heads]
    stats, gradients = [], []
    for tid, (x, y) in enumerate(probes):
        captured = []
        hook = model.last[tid].register_forward_pre_hook(
            lambda module, inputs: captured.append(inputs[0].detach()))
        try:
            with torch.set_grad_enabled(final):
                logits = model(x.to(problem.device), t=tid)
                if final:
                    labels = torch.tensor(problem.task_classes[tid], device=problem.device)
                    targets = torch.searchsorted(labels, y.to(problem.device)).long()
                    loss = F.cross_entropy(logits, targets)
                    grads = torch.autograd.grad(loss, params, allow_unused=True)
                    gradients.append(torch.cat([
                        (g if g is not None else torch.zeros_like(p)).flatten()
                        for p, g in zip(params, grads)
                    ]).cpu())
        finally:
            hook.remove()
        stats.append(representation_metrics(captured[0]))
    return stats, gradient_metrics(gradients) if final else {}


def train_genotype(geno, problem, epochs=10, seed=0, probe_size=128):
    """Train a fresh network and return JSON-compatible measurements."""
    set_seed(seed)
    trainer = Evaluator(seed, problem, 'Adam', 1e-3, [epochs] * problem.nTasks,
                        32, probe_size, 0.1, problem.device)
    model = problem.search_space.get_model(geno, taskcla=problem.taskcla).to(problem.device)
    tests = [DataLoader(exp.dataset, batch_size=128) for exp in problem.test_stream]
    probes, matrix, history, best = [], [], [], []
    for stage in range(problem.nTasks):
        train, val = trainer.task_loaders(stage)
        result = trainer.train_per_task(model, train, val, epochs, stage)
        best.append(float(result['best_val_acc']))
        # Evaluation loader iterators consume RNG even when shuffle=False.
        with torch.random.fork_rng(devices=[]):
            probes.append(next(iter(val))[:2])
            matrix.append([
                problem.eval_per_task(model, loader, tid, torch.tensor(problem.task_classes[tid]))['acc']
                for tid, loader in enumerate(tests)
            ])
            stats, gc = measure_stage(model, problem, probes, stage == problem.nTasks - 1)
            history.append(stats)

    last = history[-1]
    return {
        'genotype': list(map(int, geno)), 'task_classes': [list(map(int, c)) for c in problem.task_classes],
        'best_val_acc': best, **continual_metrics(matrix), **gc,
        'ER_per_stage': [[s['ER'] for s in row] for row in history],
        'b_ER_per_stage': [float(np.mean([s['normalized_ER'] for s in row])) for row in history],
        'Singular_values_per_stage': [[s['Singular_values'] for s in row] for row in history],
        'ER_per_task': [s['ER'] for s in last],
        'Normalized_ER_per_task': [s['normalized_ER'] for s in last],
        'b_ER': float(np.mean([s['normalized_ER'] for s in last])),
        'Singular_values': [s['Singular_values'] for s in last],
        'Feature_dim': last[0]['Feature_dim'],
        'Dead_neuron_ratio': [s['Dead_neuron_ratio'] for s in last],
        'probe_samples_per_task': [s['samples'] for s in last],
    }


def run_genotypes(list_genos, output='exp_results/SplitMNIST/full', data_root=None,
                  epochs=10, seed=0, probe_size=128, device=None, start=0, limit=None):
    """Save one atomic JSON per genotype. Reruns skip matching completed records."""
    if min(epochs, probe_size) < 1 or start < 0 or (limit is not None and limit < 1):
        raise ValueError('Invalid epochs, probe_size, start or limit')
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(seed)
    problem = Problem('SplitMNIST', SS_201(in_channels=1), 5, len(list_genos), data_root, device)
    config = dict(benchmark=problem.name, seed=seed, epochs_per_task=epochs,
                  probe_size=probe_size, optimizer='Adam', lr=0.001, batch_size=32,
                  val_ratio=0.1, device=str(device), data_root=str(data_root))
    folder = Path(output) / f'seed{seed}_epochs{epochs}_probe{probe_size}'
    folder.mkdir(parents=True, exist_ok=True)
    stop = len(list_genos) if limit is None else min(start + limit, len(list_genos))
    for i in range(start, stop):
        geno = list(map(int, list_genos[i]))
        path = folder / f'{i:06d}_{"".join(map(str, geno))}.json'
        if path.exists():
            saved = json.loads(path.read_text(encoding='utf8'))
            if saved['config'] != config or saved['genotype'] != geno:
                raise ValueError(f'Incompatible result at {path}. Choose another output folder.')
            continue
        print(f'[{i + 1}/{stop}] {geno}', flush=True)
        record = train_genotype(geno, problem, epochs, seed, probe_size)
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(config=config, **record), allow_nan=False), encoding='utf8')
        tmp.replace(path)
        print(path, {k: record[k] for k in ('AIA', 'AA', 'b_ER', 'b_GC')}, flush=True)
    return folder


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--genos', default='list_unique_genotypes.p', help='Trusted local pickle')
    parser.add_argument('--output', default='exp_results/SplitMNIST/full')
    parser.add_argument('--data-root')
    parser.add_argument('--device')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--probe-size', type=int, default=128)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--limit', type=int)
    args = vars(parser.parse_args())
    with open(args.pop('genos'), 'rb') as stream:
        run_genotypes(pickle.load(stream), **args)
