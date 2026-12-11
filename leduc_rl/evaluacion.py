
#medir cuanto gana el agente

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