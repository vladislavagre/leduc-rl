"""
Q-learning tabular para Leduc Hold'em.

Basado en qlearning.py de la práctica del Taxi, con tres cambios:
  1. La tabla Q es un DICCIONARIO {estado: array de 4 valores} y no una matriz,
     porque nuestros estados son tuplas como ('K', None, 2, 4), no números 0..n.
  2. Solo se eligen acciones LEGALES (en póker no siempre puedes pasar o subir).
  3. Corregidos los dos fallos de la práctica:
       - el paréntesis de la ecuación de Bellman,
       - la transición final (la única con recompensa) SÍ se aprende.
"""
from collections import defaultdict
import numpy as np
from leduc_rl.epsilon_greedy import EpsilonGreedyGeom


class QLearning:
    def __init__(self, entorno, params=None, seed=None):
        params = params or {}
        self.env = entorno
        self.n_acciones = entorno.n_acciones
        self.alpha = params.get('alpha', 0.1)
        self.gamma = params.get('gamma', 1.0)
        self.epsilon_max = params.get('epsilon_max', 1.0)
        self.epsilon_min = params.get('epsilon_min', 0.01)
        self.percentage_target = params.get('percentage_target', 0.5)
        self.rng = np.random.default_rng(seed)
        # defaultdict: si un estado no se ha visto nunca, se crea con Q = 0
        self.q_table = defaultdict(lambda: np.zeros(self.n_acciones))

    # ---------- elegir acción ----------
    def mejor_accion(self, estado, legales):
        """argmax de Q pero solo entre acciones legales (empates al azar)."""
        q = self.q_table[estado][legales]
        mejores = np.flatnonzero(q == q.max())
        return legales[self.rng.choice(mejores)]

    def actuar(self, estado, legales):
        """Política voraz (epsilon = 0). Es la que se usa en evaluación."""
        return self.mejor_accion(estado, legales)

    # ---------- aprender ----------
    def update_q_table(self, estado, accion, recompensa, sig_estado, sig_legales, terminado):
        """
        Ecuación de Q-learning:
            Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]
        Si el episodio ha terminado no hay s', así que el objetivo es solo r.
        """
        if terminado:
            objetivo = recompensa
        else:
            objetivo = recompensa + self.gamma * np.max(self.q_table[sig_estado][sig_legales])
        error_td = objetivo - self.q_table[estado][accion]
        self.q_table[estado][accion] += self.alpha * error_td

    def train(self, total_episodes):
        """Entrena y devuelve la recompensa de cada episodio (curva de aprendizaje)."""
        eg = EpsilonGreedyGeom(self.epsilon_max, self.epsilon_min, total_episodes,
                               self.percentage_target, rng=self.rng)
        recompensas = np.zeros(total_episodes)
        for episodio in range(total_episodes):
            estado, legales = self.env.reset()
            terminado = False
            while not terminado:
                if eg.explorar():
                    accion = int(self.rng.choice(legales))       # explorar
                else:
                    accion = self.mejor_accion(estado, legales)  # explotar
                sig_estado, recompensa, terminado, sig_legales = self.env.step(accion)
                # ¡OJO! Actualizamos ANTES de comprobar si ha terminado
                self.update_q_table(estado, accion, recompensa, sig_estado, sig_legales, terminado)
                estado, legales = sig_estado, sig_legales
            recompensas[episodio] = recompensa
            eg.step()
        return recompensas
