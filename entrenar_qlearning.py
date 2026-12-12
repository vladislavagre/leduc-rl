import numpy as np
from rlcard.agents import RandomAgent
from leduc_rl.entorno import LeducUnAgente
from leduc_rl.qlearning import QLearning
from leduc_rl.evaluacion import jugar

np.random.seed(0) #Lo usan el rival aleatorio, la exploración del agente y los desempates
rival = RandomAgent(num_actions=4) #Crea el rival que elige al azar entre las 4 acciones

#entrenamos, 50.000 manos contra el rival aleatorio
#Crea tu ayudante (el entorno) con ese rival
entorno_train = LeducUnAgente(rival=rival, seed=0)

#crea mi agente con la libreta vacia
#le digo el entorno en que va a jugar, aplha=0,1, corrige un 10% del error cada vez
#gamma=1, no descuenta el futuro
#epsilon ya viene por defecto en el init
agente = QLearning(entorno_train, alpha=0.1, gamma=1.0)
recompensas = agente.entrenar(50000)
print('Estados que ha visto:', len(agente.q_table)) #cuenta cuántas filas tiene la libreta, es decir, cuántas situaciones distintas ha visto
print('Media últimas 5000 manos de entrenamiento:', np.mean(recompensas[-5000:]))#coge las últimas 5.000 de la lista. Los números negativos cuentan desde el final

#evaluamos, en manos NUEVAS (otra semilla) y sin explorar
"""
Un entorno nuevo, con otra semilla de cartas (1000).
Así son manos que nunca ha visto: es como estudiar con unos ejercicios y hacer el examen con otros.
Si solo hubiera memorizado, aquí fallaría.

Tu función jugar pone al agente a jugar 10.000 manos usando actuar, es decir, siempre la mejor acción,
sin explorar, y devuelve la media de lo ganado. En este paso no aprende nada:
la libreta no cambia, porque jugar nunca llama a actualizar
"""
entorno_test = LeducUnAgente(rival=rival, seed=1000)
print('Q-learning en test (voraz):', jugar(agente, entorno_test, 10000))