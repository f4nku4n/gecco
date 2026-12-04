import json
import torch
import numpy as np
import pickle as p
from pathlib import Path
from datetime import datetime

from utils.general_utils import set_seed, NumpyEncoder


class Environment:
    def __init__(self, seed, device, search_space, problem, algorithm, evaluator,
                 fully_train_iepochs, verified_performance=False, results_dir='exp_results'):
        self.seed = seed
        self.device = device
        self.search_space = search_space
        self.problem = problem
        self.algorithm = algorithm
        self.evaluator = evaluator
        self.fully_train_iepochs = fully_train_iepochs
        self.verified_performance = verified_performance
        self.results_dir = Path(results_dir)
        if len(self.fully_train_iepochs) != problem.nTasks or any(e <= 0 for e in self.fully_train_iepochs):
            raise ValueError("fully_train_iepochs must contain one positive epoch count per task")

    def setup(self):
        pass

    def return_dict(self):
        return {
            'problem': self.problem.return_dict(),
            'algorithm': self.algorithm.return_dict(),
            'search_space': self.search_space.name,
            'environment': {
                'seed': self.seed
            },
            'evaluation': {
                'list_iepochs': self.fully_train_iepochs,
                'seed': self.seed,
                'validation_split_seed': self.evaluator.seed,
                'initialization': 'fresh',
                'checkpoint_selection': 'best_validation_accuracy_per_task',
                'validation_source': 'holdout' if self.problem.val_stream is None else 'val_stream',
            },
        }

    def run(self):
        logs = {}
        self.results_dir.mkdir(parents=True, exist_ok=True)
        configs = self.return_dict()
        set_seed(self.seed)

        logs['Search'] = {}
        start = datetime.now()
        logs['Search']['start_time'] = start.strftime("%H:%M:%S %d/%m/%Y")

        # Run the search optimizer
        results = self.algorithm.do()

        end = datetime.now()
        logs['Search']['end_time'] = end.strftime("%H:%M:%S %d/%m/%Y")
        logs['Search']['duration_in_sec'] = (end - start).total_seconds()

        individuals = results if isinstance(results, list) else [results]

        start = datetime.now()
        logs['Eval'] = {'start_time': start.strftime("%H:%M:%S %d/%m/%Y")}
        with (self.results_dir / 'fitness_trend.p').open('wb') as fp:
            p.dump(self.evaluator.history, fp)
        config_path = f'{self.results_dir}/configs.json'
        with open(config_path, 'w') as fp:
            json.dump(configs, fp, indent=4, cls=NumpyEncoder)

        evaluations = [self._evaluate_individual(idv, config_path) for idv in individuals]

        end = datetime.now()
        logs['Eval']['end_time'] = end.strftime("%H:%M:%S %d/%m/%Y")
        logs['Eval']['duration_in_sec'] = (end - start).total_seconds()
        with (self.results_dir / 'logs.json').open('w') as fp:
            json.dump(logs, fp, indent=4, cls=NumpyEncoder)
        return evaluations if isinstance(results, list) else evaluations[0]

    def _evaluate_individual(self, idv, config_path):
        if self.verified_performance:
            fitness_check = self.evaluator.verify_search_result(idv)
            if not fitness_check.get('skipped'):
                print(f"Search {fitness_check['metric']}: {fitness_check['F']:.6f} (verified)")

        weights_path = f'{self.results_dir}/{idv.hashX}.pt'
        result_path = f'{self.results_dir}/{idv.hashX}.json'
        set_seed(self.seed)
        fully_trained_model = self.evaluator.fully_train(
            idv.X, self.fully_train_iepochs, self.seed,
        )
        torch.save({key: value.detach().cpu() for key, value in fully_trained_model.state_dict().items()}, weights_path)
        test_accuracies = self.problem.evaluate_full_tasks(fully_trained_model)
        test_aa = float(np.mean(list(test_accuracies.values())))
        print(f"Fully trained test AA: {test_aa:.6f}")
        json.dump({
            'hashX': idv.hashX,
            'genotype': idv.X,
            'phenotype': idv.phenotype,
            'search_F': idv.F,
            'matrix_val_accs': idv.add_data['matrix_val_accs'],
            'test_accuracies': test_accuracies,
            'test_aa': test_aa,
            'weights_file': weights_path,
            'configs_file': config_path,
        }, open(result_path, 'w'), indent=4, cls=NumpyEncoder)
        print(f"Saved fully trained weights and results to {self.results_dir.resolve()}")
        return {
            'best_idv': idv,
            'fully_trained_model': fully_trained_model,
            'test_accuracies': test_accuracies,
            'test_aa': test_aa,
            'weights_path': weights_path,
            'results_path': result_path,
            'configs_path': config_path,
        }
