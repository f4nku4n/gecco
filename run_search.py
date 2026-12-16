import argparse

from algorithm import RandomSearch, ArchCraft, NSGA2
from base import Environment, Evaluator, Problem
from search_spaces import SS_201
from utils.general_utils import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description='Run continual-learning NAS search.')
    parser.add_argument('--problem', default='SplitMNIST',
                        help='Benchmark name, for example SplitMNIST or SplitCIFAR10.')
    parser.add_argument('--algorithm', choices=('RandomSearch', 'ArchCraft', 'NSGA2'),
                        default='RandomSearch')
    parser.add_argument('--metrics', nargs='+',
                        choices=('AIA', 'AA', 'LA', 'BWT', 'AF', 'b_ER', 'b_GC'),
                        default=None, metavar='METRIC',
                        help='Fitness metrics; defaults to AIA.')
    parser.add_argument('--n-tasks', type=int, default=5)
    parser.add_argument('--max-evals', type=int, default=200)
    parser.add_argument('--seed', type=int, default=44)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--data-root', default='/Data/quanphm/datasets')
    parser.add_argument('--population-size', type=int, default=10)
    parser.add_argument('--search-epochs', type=int, default=5,
                        help='Training epochs per task during search.')
    parser.add_argument('--fully-train-epochs', type=int, default=10,
                        help='Training epochs per task for final evaluation.')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    device = args.device
    problem_name = args.problem
    algorithm_name = args.algorithm
    list_metrics = tuple(args.metrics or ('AIA',))

    in_channels = 3
    if 'MNIST' in problem_name:
        in_channels = 1
    search_space = SS_201(in_channels=in_channels)
    seed = args.seed
    set_seed(seed)
    problem_config = {
        'name': problem_name,
        'search_space': search_space,
        'nTasks': args.n_tasks,
        'data_root': args.data_root,
        'maxEvals': args.max_evals,
        'device': device
    }
    problem = Problem(**problem_config)

    evaluator_config = {
        'env_seed': seed,
        'problem': problem,
        'optimizer': 'Adam',
        'lr': 1e-3,
        'list_iepochs': [args.search_epochs] * problem_config['nTasks'],
        'train_batch_size': 32,
        'val_batch_size': 128,
        'val_ratio': 0.1,
        'device': device
    }
    evaluator = Evaluator(**evaluator_config)

    if algorithm_name == 'RandomSearch':
        algorithm = RandomSearch(problem=problem, evaluator=evaluator, list_metrics=list_metrics)
    elif algorithm_name == 'ArchCraft':
        algorithm = ArchCraft(popSize=args.population_size, problem=problem, evaluator=evaluator,
                              list_metrics=list_metrics)
    elif algorithm_name == 'NSGA2':
        algorithm = NSGA2(popSize=args.population_size, problem=problem, evaluator=evaluator,
                          list_metrics=list_metrics)
    else:
        raise ValueError(f'Unsupported algorithm: {algorithm_name}')

    str_list_metrics = '-'.join(list_metrics)
    results_dir = f"exp_results/{problem.name}/{algorithm.name}/{str_list_metrics}/{problem.name}_{problem.nTasks}_{algorithm.name}_{str_list_metrics}_MaxEvals-{problem.maxEvals}_Seed-{seed}"
    env_config = {
        'seed': seed,
        'device': device,
        'search_space': search_space,
        'problem': problem,
        'algorithm': algorithm,
        'evaluator': evaluator,
        'fully_train_iepochs': [args.fully_train_epochs] * problem.nTasks,
        'results_dir': results_dir,
    }

    env = Environment(**env_config)
    env.setup()
    results = env.run()
