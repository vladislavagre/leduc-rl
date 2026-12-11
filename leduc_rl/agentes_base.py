import numpy as np

#los agentes que no aprenden

#ponemos nombre a los numeros de las acciones
CALL, RAISE, FOLD, CHECK = 0, 1, 2, 3

class AgenteAleatorio:
    def actuar(self, estado, legales):
        accion = np.random.choice(legales) #elige una accion al azar entre las q se puede, las legales
        return accion #y la devuelve

class AgenteReglas:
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
        for accion in preferencias: #preferencias = [CHECK, FOLD]
            if accion in legales: #legales = [0, 1, 2]
                #accion = CHECK(3) ¿Está 3 en [0, 1, 2]? No, sigue
                #accion = FOLD(2) ¿Está 2 en [0, 1, 2]? Sí, return accion devuelve 2(retirarse) y la función termina.
                return accion #el bucle va probando preferencias en orden
        return legales[0] #por si ninguna era legal
    #por si acaso, por si el bucle ha probado todas las preferencias y ninguna era regal. Por seguridad, aunque en la práctica nunca llega a usarse

"""
PREGUNTAS REPASO

1.¿Para qué sirve un baseline, si no aprende nada?

Un baseline es un agente sencillo que no aprende y sirve de listón para comparar.
El aleatorio (−0,11) es el mínimo y si mi agente no le gana, no ha aprendido nada.
El de reglas (+0,83) es lo que se consigue con sentido común sin aprender.
Si mi Q-learning supera a los dos, demuestro que aprender sirve de algo.

2.¿Por qué el agente aleatorio elige entre legales y no entre las 4 acciones?

Si el agente eligiera una acción no legal(por ejemplo pasar cuando el rival ha subido), el juego daría error.
Por eso solo puede elegir entre las legales

"""