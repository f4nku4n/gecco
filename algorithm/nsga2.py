from algorithm import ArchCraft
from genetic.rank_and_crowding_distance import RankAndCrowdingSurvival

class NSGA2(ArchCraft):
    def __init__(self, popSize, problem, evaluator, list_metrics=('AIA', 'b_ER')):
        super().__init__(popSize, problem, evaluator)
        self.name = 'NSGA2'

        self.list_metrics = list_metrics
        self.survival = RankAndCrowdingSurvival()

    def evaluate(self, X):
        for idv in X:
            entry = self.evaluator.evaluate(idv, self.list_metrics)
            all_scores = []
            for metric in self.list_metrics:
                score = entry[metric]
                if metric in ['b_GC', 'BWT']:
                    score = (score + 1) / 2
                if metric not in ['AF']:
                    score *= -1
                all_scores.append(score)
            idv.F = all_scores
            self.evaluator.history.append({'X': idv.X, 'F': idv.F, 'all_scores': entry})

    def selection(self, PO):
        pop = self.survival.do(PO, self.popSize)
        self.pop = pop

    def finalize(self):
        return self.pop
