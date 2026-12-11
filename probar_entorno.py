"""
Día 1: comprobar que el entorno funciona.
Juega N manos con el agente aleatorio y el de reglas contra un rival aleatorio
y muestra la recompensa media.
"""
import numpy as np
from rlcard.agents import RandomAgent
from leduc_rl.entorno_claude import LeducUnAgente
from leduc_rl.agentes_base import AgenteAleatorio, AgenteReglas


def jugar(agente, entorno, n_manos):
    recompensas = []
    for _ in range(n_manos):
        estado, legales = entorno.reset()
        terminado = False
        while not terminado:
            accion = agente.actuar(estado, legales)
            estado, recompensa, terminado, legales = entorno.step(accion)
        recompensas.append(recompensa)
    return np.array(recompensas)


if __name__ == '__main__':
    SEMILLA = 0
    rival = RandomAgent(num_actions=4)

    # Una mano de ejemplo para ver qué devuelve el entorno
    entorno = LeducUnAgente(rival=rival, seed=SEMILLA)
    estado, legales = entorno.reset()
    print('Estado inicial:', estado, '| acciones legales:', legales)

    for nombre, agente in [('Aleatorio', AgenteAleatorio(SEMILLA)), ('Reglas', AgenteReglas())]:
        entorno = LeducUnAgente(rival=rival, seed=SEMILLA)
        r = jugar(agente, entorno, 10000)
        print(f'{nombre:10s} vs rival aleatorio: {r.mean():+.3f} ± {r.std():.3f} ciegas por mano')
