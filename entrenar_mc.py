import numpy as np
from rlcard.agents import RandomAgent
from leduc_rl.entorno import LeducUnAgente
from leduc_rl.montecarlo import MonteCarlo #traemos Monte Carlo
from leduc_rl.evaluacion import jugar

np.random.seed(0)
rival = RandomAgent(num_actions=4)

#entreno
entorno_train = LeducUnAgente(rival=rival, seed=0)
agente = MonteCarlo(entorno_train, alpha=0.1, gamma=1.0) #creamos un MonteCarlo
recompensas = agente.entrenar(50000)
print('Estados que ha visto:', len(agente.q_table))
print('Media últimas 5000 manos de entrenamiento:', np.mean(recompensas[-5000:]))

#evaluamos en manos nuevas, sin explorar
entorno_test = LeducUnAgente(rival=rival, seed=1000)
print('Monte Carlo en test (voraz):', jugar(agente, entorno_test, 10000))  

