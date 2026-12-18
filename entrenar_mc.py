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

"""
RESULTADOS Y CONCLUSIONES MONTE CARLO (rival aleatorio, semilla 0, 50.000 manos de entreno, 10.000 de test)

lo q me sale:
    Estados que ha visto: 84
    Media ultimas 5000 manos de entrenamiento: 1.2191
    Monte Carlo en test (voraz): 1.3026

tabla comparando todo (ciegas por mano en test):
    aleatorio    -0.11
    reglas       +0.83
    Monte Carlo  +1.30
    Q-learning   +1.47
-> los dos metodos q aprenden superan a los dos baselines. aprender sirve.
-> con estos hiperparametros (alpha=0.1) Q-learning sale algo mejor q Monte Carlo.
-> ojo: es UNA sola semilla. en la leccion 6 lo repito con 5 semillas para ver si la
   diferencia es real o es suerte.

PREGUNTAS TRAMPA DE MONTE CARLO

1. ¿Diferencia principal entre Q-learning y Monte Carlo?
   usan la MISMA libreta y eligen acciones IGUAL (explorar/explotar). cambia CUANDO y CON QUE aprenden:
     - Q-learning aprende en CADA paso, con lo q CREE q vale el estado siguiente:
           objetivo = r + gamma * max Q(s')      (esto se llama "bootstrapping")
     - Monte Carlo ESPERA a q acabe la mano y aprende con lo q REALMENTE gano:
           objetivo = G
   ejemplo tonto: Q-learning es el alumno q corrige sus apuntes despues de cada ejercicio
   con lo q el cree q es la respuesta. Monte Carlo espera a q le devuelvan el examen
   corregido y corrige todo con la nota real.

2. ¿Por qué Monte Carlo encaja en Leduc? ¿Dónde NO se podría usar?
   pq las manos SIEMPRE terminan y son cortisimas (como mucho ~4 decisiones mias),
   asi q siempre llego a saber G enseguida.
   NO se podria usar en problemas donde un episodio puede no acabar nunca (o dura
   muchisimo), pq nunca sabrias G y nunca aprenderias.

3. ¿Por qué Monte Carlo sale peor (+1.30) q Q-learning (+1.47) con el mismo alpha?
   pq G cambia MUCHO de una mano a otra por el azar de las cartas, aunque juegue igual.
   ejemplo: tengo K y subo. en una mano el rival tiene pareja y pierdo -3, en otra se
   retira y gano +1, en otra gano +4 enseñando cartas. Monte Carlo corrige la libreta
   con cada uno de esos G tal cual -> la libreta "baila" mucho (mucha VARIANZA).
   Q-learning en cambio corrige con su estimacion del estado siguiente, q ya es una
   especie de media de muchas manos -> es mas estable.
   (con otro alpha la cosa podria cambiar: en el barrido de la leccion 6 lo compruebo)

4. ¿Por qué se recorre la trayectoria al revés (reversed)?
   pq el G de un paso depende del G del paso siguiente:  G = recompensa + gamma * G_siguiente
   empezando por el final, voy acumulando G hacia atras y lo calculo todo en una pasada.
   en leduc ademas, como la recompensa solo llega al final y gamma = 1, G acaba siendo
   la recompensa final para todos los pasos de la mano.

EXTRA: ¿por qué MonteCarlo hereda de QLearning?  (class MonteCarlo(QLearning))
   pq comparten casi todo: la libreta, alpha, gamma, epsilon, mejor_accion y actuar.
   solo cambia entrenar(). asi no repito codigo y la comparacion es JUSTA: los dos
   metodos son identicos salvo la forma de aprender.
   ejemplo tonto: un coche electrico es un coche (ruedas, volante...) pero cambia el motor.
"""