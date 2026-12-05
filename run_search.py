from algorithm import RandomSearch, ArchCraft, NSGA2
from base import Environment, Evaluator, Problem
from search_spaces import SS_201
from utils.general_utils import set_seed

if __name__ == '__main__':
    device = 'cuda'
    problem_name = 'SplitMNIST'
    algorithm_name = 'RandomSearch'

    in_channels = 3
    if 'MNIST' in problem_name:
        in_channels = 1
    search_space = SS_201(in_channels=in_channels)
    seed = 42
    set_seed(seed)
    problem_config = {
        'name': problem_name,
        'search_space': search_space,
        'nTasks': 5,
        'data_root': '/Data/quanphm/datasets',
        'maxEvals': 20,
        'device': device
    }
    problem = Problem(**problem_config)

    evaluator_config = {
        'env_seed': seed,
        'problem': problem,
        'optimizer': 'Adam',
        'lr': 1e-3,
        'list_iepochs': [2] * problem_config['nTasks'],
        'train_batch_size': 32,
        'val_batch_size': 128,
        'val_ratio': 0.1,
        'device': device
    }
    evaluator = Evaluator(**evaluator_config)

    if algorithm_name == 'RandomSearch':
        metric = 'AIA'
        algorithm = RandomSearch(problem=problem, evaluator=evaluator, metric=metric)
        str_list_metrics = metric
    elif algorithm_name == 'ArchCraft':
        metric = 'AIA'
        algorithm = ArchCraft(popSize=10, problem=problem, evaluator=evaluator, metric=metric)
        str_list_metrics = metric
    elif algorithm_name == 'NSGA2':
        list_metrics = ('AIA', 'b_ER')
        algorithm = NSGA2(popSize=10, problem=problem, evaluator=evaluator, list_metrics=list_metrics)
        str_list_metrics = '-'.join(list(list_metrics))
    else:
        raise ValueError()

    if algorithm_name == 'NSGA2':
        results_dir = f"exp_results/{problem.name}_{problem.nTasks}_{algorithm.name}_{str_list_metrics}_MaxEvals-{problem.maxEvals}_Seed-{seed}"
    else:
        results_dir = f"exp_results/{problem.name}_{problem.nTasks}_{algorithm.name}_MaxEvals-{problem.maxEvals}_Seed-{seed}"
    env_config = {
        'seed': seed,
        'device': device,
        'search_space': search_space,
        'problem': problem,
        'algorithm': algorithm,
        'evaluator': evaluator,
        'fully_train_iepochs': [10] * problem.nTasks,
        'verified_performance': False,
        'results_dir': results_dir,
    }

    env = Environment(**env_config)
    env.setup()
    results = env.run()
