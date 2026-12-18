import numpy as np
from leduc_rl.qlearning import QLearning
from leduc_rl.epsilon_greedy import EpsilonGreedy

class MonteCarlo(QLearning):
    #montecarlo es un Qlearning pero cambia entrenar()

    def entrenar(self, num_episodios):
        eg = EpsilonGreedy(self.epsilon_max, self.epsilon_min, num_episodios, self.porcentaje)
        recompensas = []
        for episodio in range(num_episodios):
            trayectoria = [] #apuntamos lo que hacemos durante la mano
            estado, legales = self.env.reset()
            terminado = False

            #jugamos la mano entera, sin aprender, solo apuntando
            while not terminado:
                if eg.explorar():
                    accion = np.random.choice(legales)
                else:
                    accion = self.actuar(estado,legales)

                sig_estado, recompensa, terminado, sig_legales = self.env.step(accion)
                #añade una tupla de 3 cosas a la lista
                trayectoria.append((estado, accion, recompensa))
                estado, legales = sig_estado, sig_legales

            #aprendemos, al final, recorriendo la mano del final al principio
            G = 0
            for estado, accion, recompensa in reversed(trayectoria):
                #G = recompensa de este paso + gamma*(G que llevaba acumulado)
                G = recompensa + self.gamma * G
                #error = objetivo − Q(estado, accion)
                error = G - self.q_table[estado][accion]
                #corregir Q(estado, accion) hacia G:  Q = Q + alpha*error
                self.q_table[estado][accion] = self.q_table[estado][accion] + self.alpha * error

            recompensas.append(G)
            eg.step()
        return recompensas
