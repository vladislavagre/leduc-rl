import numpy as np
from rlcard.agents import RandomAgent
from leduc_rl.entorno import LeducUnAgente

#ponemos nombre a los numeros de las acciones
CALL, RAISE, FOLD, CHECK = 0, 1, 2, 3

class MiAgenteAleatorio:
    def actuar(self, estado, legales):
        accion = np.random.choice(legales) #elige una accion al azar entre las q se puedes
        return accion #y la devuelve

class MiAgenteReglas:
    def actuar(self, estado, legales):
        mano, publica, mis_fichas, fichas_rival = estado 
        #desempaquetar la tupla
        if mano == publica:
            preferencias = [RAISE, CALL] #tengo pareja
        elif mano == "K":
            preferencias = [RAISE, CALL]
        elif mano == "Q":
            preferencias = [CHECK, CALL]
        else:
            preferencias = [CHECK, FOLD]

        #prueba las acciones en orden de preferencia
        #y devuelve la primera legal
        for accion in preferencias:
            if accion in legales:
                return accion
        return legales[0] #por si ninguna era legal

def jugar(agente, entorno, n_manos):
    total = 0
    for i in range(n_manos):
        estado, legales = entorno.reset() #empieza una mano y devuelve (estado, legales)
        terminado = False
        while not terminado:
            accion = agente.actuar(estado, legales)
            estado, recompensa, terminado, legales = entorno.step(accion)#aplica tu acción, deja jugar al rival y devuelve 4 cosas(nuevo_estado, recompensa, terminado, nuevas_legales)
        total = total + recompensa
    return total / n_manos #media de lo ganado por mano


np.random.seed(0)
rival = RandomAgent(num_actions=4)
entorno = LeducUnAgente(rival=rival, seed=0)
print('Aleatorio:', jugar(MiAgenteAleatorio(), entorno, 10000))
print('Reglas:   ', jugar(MiAgenteReglas(), entorno, 10000))