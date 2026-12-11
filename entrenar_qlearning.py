"""
Día 2: entrenar Q-learning contra un rival aleatorio y compararlo con los baselines.
"""
import numpy as np
from rlcard.agents import RandomAgent
from leduc_rl.entorno_claude import LeducUnAgente
from leduc_rl.agentes_base_claude import AgenteAleatorio, AgenteReglas
from leduc_rl.qlearning import QLearning
from leduc_rl.evaluacion import evaluar

SEMILLA = 0
EPISODIOS_TRAIN = 50000
MANOS_TEST = 10000

if __name__ == '__main__':
    np.random.seed(SEMILLA)  # el RandomAgent de RLCard usa np.random global
    rival = RandomAgent(num_actions=4)

    # 1) Entrenar
    entorno_train = LeducUnAgente(rival=rival, seed=SEMILLA)
    agente = QLearning(entorno_train, params={'alpha': 0.1, 'gamma': 1.0}, seed=SEMILLA)
    curva = agente.train(EPISODIOS_TRAIN)
    print(f'Estados visitados: {len(agente.q_table)}')
    print(f'Recompensa media últimos 5000 episodios de entrenamiento: {curva[-5000:].mean():+.3f}')

    # 2) Evaluar en modo voraz con OTRA semilla (manos que no ha visto)
    for nombre, a in [('Aleatorio', AgenteAleatorio(SEMILLA)), ('Reglas', AgenteReglas()), ('Q-learning', agente)]:
        entorno_test = LeducUnAgente(rival=rival, seed=SEMILLA + 1000)
        r = evaluar(a, entorno_test, MANOS_TEST)
        print(f'{nombre:10s}: {r.mean():+.3f} ± {r.std():.3f} ciegas por mano')
