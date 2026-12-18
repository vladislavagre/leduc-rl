from collections import defaultdict
import numpy as np
from leduc_rl.epsilon_greedy import EpsilonGreedy

class QLearning:

    #__init__ guarda los hiperparámetros(gamma...) y crea la libreta(tabla Q)
    #defaultdict() es un diccionario inteligente, si le pido un estado q nunca ha visto, 
    #en vez de dar error, lo crea solo con [0,0,0,0], asi no creo a mano todas las situaciones posibles

    def __init__(self, entorno, alpha=0.1, gamma=1.0, epsilon_max=1.0,
                 epsilon_min=0.01, porcentaje=0.5):
        self.env = entorno
        self.alpha = alpha #cuento corrijo. Se utiliza al final
        self.gamma = gamma # cuanto me importa el futuro. Se utiliza SOLO en objetivo(multiplicando al maxQ de sig_estado)
        self.epsilon_max = epsilon_max
        self.epsilon_min = epsilon_min
        self.porcentaje = porcentaje
        #libreta, Estado:[Q igualar, Q subir, Q retirarse, Q pasar]
        self.q_table = defaultdict(lambda: np.zeros(entorno.num_acciones))

    #mejor_accion mira la fila del estado y elige la accion con el Q mas alto, entre los legales
    #si hay empate, elige una de las empatadas al azar
    #devuelve una acción

    def mejor_accion(self, estado, legales):
        q = self.q_table[estado][legales] #los Q solo de acciones legales
        mejores = np.flatnonzero(q == q.max()) #POSICIONES que empatan en el maximo
        posicion = np.random.choice(mejores) #una posicion al azar entre las empzatadas
        return legales[posicion] #traducimos la posicion a accion

    #devuelve una acción, la usa jugar() para evaluar
    #siempre la mejor, nunca explora(epsilon = 0)

    def actuar(self, estado, legales):
        #modo voraz(epsilon=0)
        return self.mejor_accion(estado, legales)

    #no devuelve nada, solo actualiza la libreta
    #estado: donde estaba ANTES de actuar
    #sig_estado y sig_legales: donde estoy y que puedo hacer AHORA
    #terminado: booleano

    def actualizar(self, estado, accion, recompensa, sig_estado, sig_legales, terminado):
        if terminado: 
            objetivo = recompensa
        else: 
            #eq objetivo = recomenpensa + gamma*(mejor Q de estado siguiente)
            objetivo = recompensa + self.gamma * np.max(self.q_table[sig_estado][sig_legales])
                                                        #la fila del estado siguiente, solo las casillas de sus acciones legales
        #eq error = objetivo - Q(estado(s1), accion(subir))
        error = objetivo - self.q_table[estado][accion] #cuanto me he equivocado
        #eq Q_nuevo = Q_viejo + alpha*error
        self.q_table[estado][accion] = self.q_table[estado][accion] + self.alpha * error

    #devuelve la lista de recompensas, una por mano
    #es el bucle de aprendizaje
    """
    Mini resumen:
    crear el epsilon-greedy
    para cada mano:
        empezar la mano (reset)
        mientras no termine:
            si toca explorar: acción legal al azar
            si no: la mejor según la libreta
            aplicar la acción(step): me da sig_estado, recompensa, terminado, sig_legales
            APRENDER(actualizar) con lo que acaba de pasar
            avanzar: lo siguiente pasa a ser lo actual
        apuntar lo que gané en esta mano
        bajar epsilon un poco
    devolver la lista de lo ganado
    """
    def entrenar(self, num_episodios):
        eg = EpsilonGreedy(self.epsilon_max, self.epsilon_min, num_episodios, self.porcentaje)
        recompensas = []
        for episodio in range(num_episodios):
            estado, legales = self.env.reset()
            terminado = False
            while not terminado:
                if eg.explorar():
                    accion = np.random.choice(legales)
                else:
                    accion = self.actuar(estado,legales)
                #damos el paso
                sig_estado, recompensa, terminado, sig_legales = self.env.step(accion)
                #y actualizamos
                self.actualizar(estado, accion, recompensa, sig_estado, sig_legales, terminado)

                estado, legales = sig_estado, sig_legales
            recompensas.append(recompensa)
            eg.step() #al acabar la mano, epsilon baja un poco
        return recompensas
