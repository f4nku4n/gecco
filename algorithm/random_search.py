from genetic import Individual

class RandomSearch:
    def __init__(self, problem, evaluator, metric):
        self.name = 'RandomSearch'
        self.problem = problem  # Search space
        self.evaluator = evaluator  # Fitness evaluator
        self.metric = metric

    def evaluate(self, idv):
        self.evaluator.evaluate(idv, (self.metric, ))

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
            'search_metric': self.metric
        }
