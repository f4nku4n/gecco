from genetic import Individual
import numpy as np

class RandomSearch:
    def __init__(self, problem, evaluator, list_metrics=('AIA', )):
        self.name = 'RandomSearch'
        self.problem = problem  # Search space
        self.evaluator = evaluator  # Fitness evaluator
        self.list_metrics = list_metrics

    def evaluate(self, idv):
        entry = self.evaluator.evaluate(idv, self.list_metrics)
        all_scores = []
        for metric in self.list_metrics:
            score = entry[metric]
            if metric in ['b_GC', 'BWT']:
                score = (score + 1) / 2
            if metric in ['AF']:
                score = -score
            all_scores.append(score)
        idv.F = np.mean(all_scores)
        self.evaluator.history.append({'X': idv.X, 'F': idv.F, 'all_scores': entry})

    def do(self):
        list_hashX = []
        best_idv = None
        while self.evaluator.nEvals < self.problem.maxEvals:
            while True:
                idv = Individual()
                idv.X = self.problem.search_space.sample()
                idv.hashX = ''.join([str(x) for x in idv.X])
                if idv.hashX not in list_hashX:
                    list_hashX.append(idv.hashX)
                    idv.phenotype = self.problem.search_space.decode(idv.X)
                    idv.model = self.problem.search_space.get_model(idv.X, taskcla=self.problem.taskcla)
                    self.evaluate(idv)

                    if best_idv is None or idv.F > best_idv.F:
                        best_idv = idv
                    break
        return best_idv

    def return_dict(self):
        return {
            'name': self.name,
        }
