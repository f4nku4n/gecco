"""Evaluate saved SplitMNIST search results on test data after each task."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dominates(first, second):
    return all(a <= b for a, b in zip(first, second)) and any(
        a < b for a, b in zip(first, second)
    )


def write_csv(path, rows):
    pending = path.with_suffix(".tmp")
    with pending.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("exp_results/SplitMNIST"))
    parser.add_argument("--output", type=Path, default=Path("exp_results/summary/test_aia"))
    parser.add_argument("--data-root", default=str(Path("data").resolve()))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--plan", action="store_true", help="Count candidates without training")
    args = parser.parse_args()

    runs = []
    for method in ("NSGA2", "RandomSearch", "ArchCraft"):
        for config_path in sorted((args.root / method).glob("*/*/configs.json")):
            config = read(config_path)
            pool = [read(path) for path in sorted(config_path.parent.glob("*.json"))
                    if path.name not in ("configs.json", "logs.json")]
            pool = [candidate for candidate in pool if "hashX" in candidate]
            if not pool:
                continue
            if method == "NSGA2":
                pool = [candidate for candidate in pool if not any(
                    dominates(other["search_F"], candidate["search_F"]) for other in pool
                )]
            elif len(pool) != 1:
                raise ValueError(f"Expected one result in {config_path.parent}")
            runs.append((method, config_path, config, pool))
    if not runs:
        parser.error(f"No saved search runs in {args.root}")
    for method in ("NSGA2", "RandomSearch", "ArchCraft"):
        counts = [len(pool) for name, _, _, pool in runs if name == method]
        print(f"{method}: {sum(counts)} candidates across {len(counts)} runs", flush=True)
    if args.plan:
        return

    import torch
    from base import Evaluator, Problem
    from base.evaluator import compute_cl_metrics
    from search_spaces import SS_201
    from utils.general_utils import set_seed

    candidate_rows, best_rows = [], []
    for method, config_path, config, pool in runs:
        objectives = config_path.parent.parent.name
        seed = config["environment"]["seed"]
        evaluation = config.get("evaluation") or config["fully_train"]
        spec = config["problem"]
        rows = []
        destination = args.output / method / objectives / config_path.parent.name
        destination.mkdir(parents=True, exist_ok=True)
        evaluator = None
        for candidate in pool:
            genotype = candidate["hashX"]
            result_path = destination / f"{genotype}.json"
            if result_path.exists():
                matrix = read(result_path)["matrix_test_accs"]
            else:
                if evaluator is None:
                    set_seed(seed)
                    problem = Problem(name=spec["name"], search_space=SS_201(in_channels=1),
                                      nTasks=spec["nTasks"], data_root=args.data_root,
                                      maxEvals=spec["maxEvals"], device=args.device)
                    expected = spec.get("task_classes") or config["task_classes"]
                    if problem.task_classes != expected:
                        raise ValueError(f"Task classes differ from saved run {config_path}")
                    epochs = evaluation["list_iepochs"]
                    evaluator = Evaluator(evaluation["validation_split_seed"], problem,
                                          "Adam", 1e-3, epochs, 32, 128, 0.1, args.device)
                    test_rng = torch.Generator().manual_seed(seed)
                    loaders = [torch.utils.data.DataLoader(exp.dataset, batch_size=128,
                                                           generator=test_rng)
                               for exp in problem.test_stream]
                    labels = [torch.tensor(classes) for classes in problem.task_classes]

                matrix = []

                def record_stage(model, stage):
                    matrix.append([
                        problem.eval_per_task(model, loaders[task], task, labels[task])["acc"]
                        for task in range(stage + 1)
                    ])

                print(f"{method} {objectives} seed={seed} genotype={genotype}", flush=True)
                evaluator.fully_train(candidate["genotype"], epochs, evaluation["seed"],
                                      after_task=record_stage)
                pending = result_path.with_suffix(".tmp")
                pending.write_text(json.dumps({"matrix_test_accs": matrix}), encoding="utf-8")
                pending.replace(result_path)
            if [len(row) for row in matrix] != list(range(1, spec["nTasks"] + 1)):
                raise ValueError(f"Incomplete test matrix in {result_path}")
            metrics = compute_cl_metrics(matrix)
            rows.append(dict(method=method, objectives=objectives, seed=seed, genotype=genotype,
                             test_AIA=float(metrics["AIA"]), test_AA=float(metrics["AA"])))
        candidate_rows.extend(rows)
        best_rows.append(max(rows, key=lambda row: row["test_AIA"]))

    groups = defaultdict(list)
    for row in best_rows:
        groups[row["method"], row["objectives"]].append(row["test_AIA"])
    summary = [
        dict(method=method, objectives=objectives, seeds=len(scores),
             mean_test_AIA=mean(scores), std_test_AIA=stdev(scores) if len(scores) > 1 else None)
        for (method, objectives), scores in groups.items()
    ]
    summary.sort(key=lambda row: (-row["seeds"], -row["mean_test_AIA"]))
    write_csv(args.output / "candidates.csv", candidate_rows)
    write_csv(args.output / "best_by_seed.csv", best_rows)
    write_csv(args.output / "methods.csv", summary)


if __name__ == "__main__":
    main()
