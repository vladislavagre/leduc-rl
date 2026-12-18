"""
RESUMEN DOUBLE Q-LEARNING 
el problema de q-learning: en el objetivo usa max Q(sig_estado), y al principio los Q
tienen mucho ruido. si coges el maximo de varios numeros con ruido, casi siempre pillas
uno q salio alto por suerte -> q-learning es optimista de mas (sesgo de maximizacion)

la solucion: DOS libretas (qa y qb). en cada paso tiro una moneda:
  - una libreta ELIGE la mejor accion del siguiente estado
  - la OTRA dice cuanto vale esa accion
como el ruido de una y otra es distinto, es dificil q las dos se equivoquen igual

para jugar uso la suma qa + qb (lo q saben las dos)
entrenar() y actuar() NO cambian: se heredan de QLearning tal cual
"""
from collections import defaultdict
import numpy as np
from leduc_rl.qlearning import QLearning


class DoubleQLearning(QLearning):

    def __init__(self, entorno, alpha=0.1, gamma=1.0, epsilon_max=1.0,
                 epsilon_min=0.01, porcentaje=0.5):
        #super() para todo lo del __init__ de QLearning" (guardar alpha, gamma, q_table...)
        super().__init__(entorno, alpha, gamma, epsilon_max, epsilon_min, porcentaje)
        # y añadimos las dos libretas nuevas
        self.qa = defaultdict(lambda: np.zeros(entorno.num_acciones))
        self.qb = defaultdict(lambda: np.zeros(entorno.num_acciones))
        # q_table la seguimos usando para contar estados y ver la politica (= qa + qb)

    def mejor_accion(self, estado, legales):
        #igual que en QLearning pero mirando la suma de las dos libretas
        q = (self.qa[estado] + self.qb[estado])[legales]
        mejores = np.flatnonzero(q == q.max()) #POSICIONES empatadas en el maximo
        posicion = np.random.choice(mejores)
        return legales[posicion] # posicion a accion

    def actualizar(self, estado, accion, recompensa, sig_estado, sig_legales, terminado):
        #moneda, la mitad de las veces aprende A (y valora B), la otra mitad al reves
        if np.random.random() < 0.5:
            q_actualizo, q_valoro = self.qa, self.qb
        else:
            q_actualizo, q_valoro = self.qb, self.qa

        if terminado:
            objetivo = recompensa
        else:
            q_sig = q_actualizo[sig_estado][sig_legales] #la libreta que aprende ELIGE
            mejor = sig_legales[np.argmax(q_sig)]   #posicion a accion
            objetivo = recompensa + self.gamma * q_valoro[sig_estado][mejor]  #la otra VALORA

        error = objetivo - q_actualizo[estado][accion]
        q_actualizo[estado][accion] = q_actualizo[estado][accion] + self.alpha * error

        self.q_table[estado] = self.qa[estado] + self.qb[estado]
