"""
Exploración epsilon-greedy con decaimiento geométrico (como EpsilonGreedyGeom
de las prácticas, que no venía en la carpeta, así que lo reescribimos).

epsilon empieza en epsilon_max y se multiplica cada episodio por un factor fijo,
de forma que llega a epsilon_min tras un porcentaje del entrenamiento
(percentage_target). A partir de ahí se queda en epsilon_min.
"""
import numpy as np


class EpsilonGreedyGeom:
    def __init__(self, epsilon_max=1.0, epsilon_min=0.01, total_episodes=1000,
                 percentage_target=0.25, rng=None):
        self.epsilon = epsilon_max
        self.epsilon_min = epsilon_min
        n = max(1, int(total_episodes * percentage_target))
        # factor tal que epsilon_max * factor**n = epsilon_min
        self.factor = (epsilon_min / epsilon_max) ** (1.0 / n)
        self.rng = rng if rng is not None else np.random.default_rng()

    def explorar(self):
        """True con probabilidad epsilon (explorar), False si hay que explotar."""
        return self.rng.random() < self.epsilon

    def step(self):
        """Se llama al final de cada episodio."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.factor)
