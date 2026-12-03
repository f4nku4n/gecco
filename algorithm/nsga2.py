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
            self.evaluator.evaluate(idv, self.list_metrics)
            idv.F = [-score for score in idv.F]
            idv.add_data['fitness_sign'] = -1

    def selection(self, PO):
        pop = self.survival.do(PO, self.popSize)
        self.pop = pop

    def finalize(self):
        return self.pop
