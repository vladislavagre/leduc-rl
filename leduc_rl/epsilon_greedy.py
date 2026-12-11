"""
RESUMEN-RECORDATORIO EPSILON-GREEDY(explorar o explotar)

el agente tiene q decidir en cada jugada si:
  - EXPLORAR: probar una accion al azar, para descubrir cosas nuevas
  - EXPLOTAR: hacer la q mejor le ha ido hasta ahora (la de Q mas alto en su tabla)

ejemplo: te mudas a una ciudad nueva y no conoces ningun restaurante
  - al principio vas a restaurantes al azar (exploras) pq no sabes cual es bueno
  - cuando ya has probado muchos, vas casi siempre a tu favorito (explotas)
  - pero de vez en cuando pruebas uno nuevo, pr si hay alguno mejor q no conocias
si SOLO fueras al primero q probaste nunca descubririas el mejor,
y si SIEMPRE fueras al azar nunca aprovecharias lo q ya sabes

epsilon = la probabilidad de explorar
  - empieza en 1 (100% al azar, pq al principio el agente no sabe nada, su tabla Q esta a 0)
  - en cada mano se multiplica por un factor un poco menor q 1 (x0.995) y va bajando
  - llega al minimo (0.01, ed decir 1% al azar) a mitad del entrenamiento (porcentaje=0.5)
    y ahi se queda, pq siempre viene bien explorar

el factor se calcula solo para llegar al minimo justo a tiempo:
  factor = (epsilon_min / epsilon_max) ** (1 / n)   (n = manos hasta llegar al minimo)

comentario:
  - epsilon siempre en 1 -> nunca usa lo aprendido, juega igual q el agente aleatorio
  - epsilon en 0 desde el principio -> como la tabla Q esta toda a 0 elige siempre
    la misma accion y nunca descubre las demas (como ir siempre al primer restaurante)
- epsilon=0,3 significa que queremos explorar el 30% de las veces
"""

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