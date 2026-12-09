"""Evaluación de cualquier agente con método actuar(estado, legales)."""
import numpy as np


def evaluar(agente, entorno, n_manos):
    """Juega n_manos en modo voraz y devuelve la recompensa de cada mano."""
    recompensas = np.zeros(n_manos)
    for i in range(n_manos):
        estado, legales = entorno.reset()
        terminado = False
        while not terminado:
            accion = agente.actuar(estado, legales)
            estado, recompensa, terminado, legales = entorno.step(accion)
        recompensas[i] = recompensa
    return recompensas
