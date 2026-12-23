"""Retrain saved SplitMNIST candidates, sharing results only within one protocol.

python retrain_found_architectures.py --plan
python retrain_found_architectures.py --seed 42 --device cuda:0
Repeat the same command to resume. Use a separate seed per concurrent worker.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluate_search_test_aia import dominates, read
from search_spaces import SS_201
from search_spaces.nb201.utils import str2structure


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def protocol(config):
    spec = config['problem']
    ev = config.get('evaluation') or config['fully_train']
    train = config.get('evaluator', {})
    if (spec['name'] != 'SplitMNIST' or spec['nTasks'] != 5 or
            ev['initialization'] != 'fresh' or ev['validation_source'] != 'holdout' or
            ev['checkpoint_selection'] != 'best_validation_accuracy_per_task'):
        raise ValueError('Unsupported training protocol: ' + str(config))
    # New configs omit optimizer and loader settings. Match run_search.py.
    return dict(benchmark=spec['name'], seed=config['environment']['seed'],
                train_seed=ev['seed'], split_seed=ev['validation_split_seed'],
                task_classes=spec.get('task_classes') or config['task_classes'],
                epochs=ev['list_iepochs'], optimizer=train.get('optimizer', 'Adam'),
                lr=train.get('lr', 1e-3), train_batch_size=train.get('train_batch_size', 32),
                val_batch_size=train.get('val_batch_size', 128), val_ratio=train.get('val_ratio', .1))


def collect(root, seed=None, front_only=False):
    space = SS_201(in_channels=1)
    groups = {}
    for method in ('ArchCraft', 'NSGA2', 'RandomSearch'):
        for folder in sorted((root / method).glob('*/*')):
            pool = []
            for path in sorted(folder.glob('*.json')):
                record = read(path)
                if 'hashX' in record:
                    pool.append((path, record))
            for path, record in pool:
                cfg = read(path.with_name(Path(record['configs_file']).name))
                spec = protocol(cfg)
                if seed is not None and seed != spec['seed']:
                    continue
                if front_only and method == 'NSGA2' and any(
                    dominates(other['search_F'], record['search_F']) for _, other in pool
                ):
                    continue
                geno = record['genotype']
                phenotype = space.decode(geno)
                if phenotype != record['phenotype'] or ''.join(map(str, geno)) != record['hashX']:
                    raise ValueError(f'Genotype mismatch: {path}')
                key = str2structure(phenotype).to_unique_str(consider_zero=True)
                group = groups.setdefault(spec['seed'], (spec, {}))
                if group[0] != spec:
                    raise ValueError(f'Mixed training protocols for seed {spec["seed"]}: {path}')
                group[1].setdefault(key, []).append(dict(
                    genotype=geno, source=path.relative_to(root).as_posix(),
                    search_F=record['search_F'], original_test_aa=record['test_aa']))
    if not groups:
        raise ValueError(f'No matching search candidates in {root}')
    return groups


def build_evaluator(spec, device, data_root):
    from base import Problem, Evaluator
    from utils.general_utils import set_seed

    space = SS_201(in_channels=1)
    set_seed(spec['seed'])
    problem = Problem(spec['benchmark'], space, len(spec['task_classes']), 1, data_root, device)
    if problem.task_classes != spec['task_classes'] or problem.val_stream is not None:
        raise ValueError(f"Seed {spec['seed']}: expected holdout and {spec['task_classes']}, "
                         f"got {problem.task_classes}")
    return Evaluator(spec['split_seed'], problem, spec['optimizer'], spec['lr'], spec['epochs'],
                     spec['train_batch_size'], spec['val_batch_size'], spec['val_ratio'], device)


def retrain(evaluator, spec, genotype):
    from base.evaluator import compute_cl_metrics

    problem = evaluator.problem
    val = [evaluator.task_loaders(i)[1] for i in range(problem.nTasks)]
    test = [DataLoader(exp.dataset, batch_size=128, shuffle=False) for exp in problem.test_stream]
    labels = [torch.tensor(c) for c in problem.task_classes]
    matrices = {'validation': [], 'test': []}

    def record_stage(model, stage):
        # Extra evaluations must not change next task's shuffle or model state.
        py_state, np_state, mode = random.getstate(), np.random.get_state(), model.training
        try:
            with torch.random.fork_rng(devices=[] if model_device(model) == 'cpu' else None):
                for split, loaders in [('validation', val), ('test', test)]:
                    matrices[split].append([
                        float(problem.eval_per_task(model, loaders[i], i, labels[i])['acc'])
                        for i in range(stage + 1)])
        finally:
            model.train(mode)
            random.setstate(py_state)
            np.random.set_state(np_state)

    model = evaluator.fully_train(genotype, spec['epochs'], spec['train_seed'], after_task=record_stage)
    result = dict(genotype=genotype, device=str(problem.device))
    for split, matrix in matrices.items():
        result[split] = dict(Accuracy_matrix=matrix, **{
            k: np.asarray(v).tolist() for k,v in compute_cl_metrics(matrix).items()})
    result['validation'].update(evaluator.compute_descriptors(model, val))
    return result


def model_device(model):
    return next(model.parameters()).device.type


def run(args):
    groups = collect(args.root, args.seed, args.front_only)
    trained = 0
    for seed,(spec,jobs) in sorted(groups.items()):
        folder = args.output / f'seed_{seed}'
        metadata, path = folder / 'protocol.json', folder / 'results.json'
        if (metadata.exists() or path.exists()) and read(metadata) != spec:
            raise ValueError(f'Cache protocol mismatch in {folder}. Use another --output.')
        cache = read(path) if path.exists() else {}
        pending = [k for k in jobs if k not in cache]
        print(f'Seed {seed}: {sum(map(len,jobs.values()))} candidates, {len(jobs)} unique, '
              f'{len(pending)} pending', flush=True)
        if args.plan:
            continue
        if args.check or pending and (args.limit is None or trained < args.limit):
            evaluator = build_evaluator(spec, args.device, args.data_root)
            print('Verified tasks', evaluator.problem.task_classes, flush=True)
        if args.check:
            continue
        write_json(metadata, spec)
        write_json(folder / ('front_sources.json' if args.front_only else 'sources.json'), jobs)
        for key in pending:
            if args.limit is not None and trained >= args.limit:
                break
            candidate = jobs[key][0]
            print('Retraining', seed, candidate['genotype'], flush=True)
            record = retrain(evaluator, spec, candidate['genotype'])
            cache[key] = record
            write_json(path, cache)
            trained += 1
            print(f"AA={record['test']['AA']:.6f}, AIA={record['test']['AIA']:.6f}, "
                  f"original AA={candidate['original_test_aa']:.6f}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('exp_results/SplitMNIST'))
    parser.add_argument('--output', type=Path, default=Path('exp_results/retrained/SplitMNIST'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--data-root', help='MNIST root; default uses Avalanche cache')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--limit', type=int, help='Maximum number of new training jobs')
    parser.add_argument('--front-only', action='store_true', help='Only first NSGA2 front plus RS and GA')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan', action='store_true', help='Inspect inputs and cache only')
    mode.add_argument('--check', action='store_true', help='Verify task order without training')
    run(parser.parse_args())
