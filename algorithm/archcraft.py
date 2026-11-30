import random
import numpy as np

from genetic import Individual

class ArchCraft:
    def __init__(self, popSize, maxGen, problem, evaluator):
        self.name = 'ArchCraft'
        self.pop = []
        self.hashPop = []
        self.popSize = popSize
        self.maxGen = maxGen
        self.problem = problem  # Search space
        self.evaluator = evaluator  # Fitness evaluator

    def initialize(self):
        for _ in self.popSize:
            idv = Individual()
            idv.X = self.problem.search_space.sample()
            idv.hashX = ''.join([str(x) for x in idv.X])
            if idv.hashX in self.hashPop:
                continue
            self.hashPop.append(idv.hashX)
            idv.phenotype = self.problem.search_space.decode(idv.X)
            idv.model = self.problem.search_space.get_model(idv.X)
            self.pop.append(idv)

    def evaluate(self, X):
        for idv in X:
            self.evaluator.evaluate(idv, 'AIA')

    def run(self):
        self.initialize()
        self.evaluate(self.pop)
        for nGen in range(self.maxGen):
            O = self.generate_offspring()
            self.evaluate(O)
            PO = self.pop + O
            self.selection(PO)
        self.generate_offspring()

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
                    o.model = self.problem.search_space.get_model(o.X)
                    O.append(o)
                    hashO.append(o.hashX)
                    break
        return O

    def do(self):
        """The algorithm interface expected by the existing Environment.run()."""
        return self.run()
