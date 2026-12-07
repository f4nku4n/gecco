import random
import numpy as np

from genetic import Individual

class ArchCraft:
    def __init__(self, popSize, problem, evaluator, list_metrics=('AIA', ), elitism_rate=0.2):
        self.name = 'ArchCraft'
        self.pop = []
        self.hashPop = []
        self.popSize = popSize
        self.list_metrics = list_metrics
        self.elitism_rate = elitism_rate
        self.problem = problem  # Search space
        self.evaluator = evaluator  # Fitness evaluator

    def initialize(self):
        for _ in range(self.popSize):
            while True:
                idv = Individual()
                idv.X = self.problem.search_space.sample()
                idv.hashX = ''.join([str(x) for x in idv.X])
                if idv.hashX not in self.hashPop:
                    self.hashPop.append(idv.hashX)
                    idv.phenotype = self.problem.search_space.decode(idv.X)
                    idv.model = self.problem.search_space.get_model(idv.X, taskcla=self.problem.taskcla)
                    self.pop.append(idv)
                    break

    def evaluate(self, X):
        for idv in X:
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
        self.initialize()
        self.evaluate(self.pop)
        while self.evaluator.nEvals < self.problem.maxEvals:
            O = self.generate_offspring()
            self.evaluate(O)
            PO = self.pop + O
            self.selection(PO)
        return self.finalize()

    def mutation(self, idv):
        """Return a fresh Individual with exactly one cell-edge operation changed."""
        genotype = list(idv.X)
        idx = np.random.choice(len(genotype))
        list_available_ops = self.problem.search_space.return_available_ops(idx)
        list_available_ops.remove(genotype[idx])
        genotype[idx] = np.random.choice(list_available_ops)

        child = Individual()
        child.X = genotype
        child.hashX = ''.join(str(op) for op in genotype)
        return child

    def generate_offspring(self):
        O, hashO = [], []
        for idv in self.pop:
            while True:
                o = self.mutation(idv)
                if o.hashX not in hashO:
                    o.phenotype = self.problem.search_space.decode(o.X)
                    o.model = self.problem.search_space.get_model(o.X, taskcla=self.problem.taskcla)
                    O.append(o)
                    hashO.append(o.hashX)
                    break
        return O

    def selection(self, PO):
        elitism = 0.2
        e_count = int(self.popSize * elitism)
        PO.sort(key=lambda x: x.F, reverse=True)
        # descending order
        new_pop = PO[0:e_count]
        left_list = PO[e_count:]
        np.random.shuffle(left_list)

        for i in range(self.popSize - e_count):
            idx1 = random.randrange(0, len(left_list))
            indi1 = left_list.pop(idx1)
            idx2 = random.randrange(0, len(left_list))
            indi2 = left_list.pop(idx2)
            if indi1.F > indi2.F:
                new_pop.append(indi1)
            else:
                new_pop.append(indi2)

        self.pop = new_pop
        self.hashPop = [idv.hashX for idv in self.pop]

    def finalize(self):
        self.pop.sort(key=lambda x: x.F, reverse=True)
        return self.pop[0]

    def return_dict(self):
        return {
            'name': self.name,
            'popSize': self.popSize,
            'elitism_rate': self.elitism_rate
        }
