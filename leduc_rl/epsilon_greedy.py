import numpy as np

class EpsilonGreedy:
    def __init__(self, epsilon_max, epsilon_min, total_episodios, porcentaje):
        self.epsilon = epsilon_max #empezamos explorando al máximo. El que eva bajando mano a mano.Step lo va bajando
        self.epsilon_min = epsilon_min #nunca bajamos de aqui. Mínimo fijo

        #en cuantas manos queremos llegar al mínimo?
        n = int(total_episodios * porcentaje)
        #factor por el que multiplicamos epsilon en cada mano para llegar al min n manos
        self.factor = (epsilon_min/epsilon_max) ** (1/n)

    def explorar(self):
        #devuelve True si toca explorar, con prob epsilon
        if np.random.random() < self.epsilon:
            return True
        else:
            return False


    def step(self): #va bajando self.epsilon
        #se llama al final de cada mano, epsilon baja un poco
        self.epsilon = max(self.epsilon*self.factor, self.epsilon_min)
        #hasta llegar al minimo fijo