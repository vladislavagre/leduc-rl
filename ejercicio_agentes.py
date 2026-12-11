import numpy as np
from rlcard.agents import RandomAgent
from leduc_rl.entorno import LeducUnAgente
from leduc_rl.agentes_base import AgenteAleatorio, AgenteReglas
from leduc_rl.evaluacion import jugar

np.random.seed(0)
rival = RandomAgent(num_actions=4)
entorno = LeducUnAgente(rival=rival, seed=0)
print('Aleatorio:', jugar(AgenteAleatorio(), entorno, 10000))
print('Reglas:   ', jugar(AgenteReglas(), entorno, 10000))

# El aleatorio tiene −0,11, pues juega sin pensar, y se pierde por mano. Este es el min
#El agente con reglas tiene +0,83. Con la chuleta se gana casi una ciega por mano. 
#Ese es el listón que tiene que superar el agente que aprende.
