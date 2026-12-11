import rlcard

#el juego con el rival dentro

#nombres de las acciones en el orden que utiliza RLCard
#0 = call(igualar), 1 = raise(subir), 2 = fold(retirarse), 3 = check(pasar)
ACCIONES = ["call", "raise", "fold", "check"]

def codificar_estado(obs):
    #Convierte la observación de RLCard en una tupla pequeña que sirve de clave en la tabla Q
    #Ejemplo: {'hand': 'SJ', 'public_card': None, 'my_chips': 1, 'all_chips': [1, 2]} -> ('J', None, 1, 2)
    mano = obs["hand"][1] #para coger la segunda letra, tipo de SJ la J(el palo "S" no nos importa)
    if obs["public_card"] is None:
        publica = None
    else:
        publica = obs["public_card"][1]

    mis_fichas = obs["my_chips"]
    fichas_rival = sum(obs["all_chips"]) - mis_fichas
    return(mano, publica, mis_fichas, fichas_rival)

class LeducUnAgente: #creamos un ayudante(entre crupier y agente), para hacer jugar al rival él solo
    def __init__(self, rival, seed=None): #recibe quien es el rival y la semilla
        self.env = rlcard.make("leduc-holdem", config={"seed": seed}) #apunta que este es el crupier
        self.rival = rival #apunta que es el rival
        self.mi_id = 0 #apunta "yo me siento en el asiento 0"
        self.num_acciones = self.env.num_actions #apunta las 4 acciones
        self.manos_sin_decidir = 0 #contador para la memoria

    def _juega_el_rival(self, estado, jugador):
        #mientras no me toca a mi(le toca al rival) y la mano no ha acabado
        while jugador != self.mi_id and not self.env.is_over():
            accion, _ = self.rival.eval_step(estado) #el rival mira el estado y elige, devuelve dos cosas pero nos interesa la accion, _ lo tiro
            #if insinstance pregunta "es texto?"
            if isinstance(accion, str): #si la da como texto(tipo raise)
                accion = ACCIONES.index(accion) #pasamos a numero(pasa a 1)
            
            #el crupier devuelve el nuevo estadp y a quien le toca
            #so te toca al rival, se repite bucle, si me toca a mi o la mano se acabó, sale
            estado, jugador = self.env.step(accion) 
        return estado 

    def reset(self): #lo que llama el agente para empezar una mano
        self.mi_id = 1 - self.mi_id #cambio de asiento en cada mano(de 0 a 1, o de 1 a 0), el agente tiene que aprender desde las dos posiciones, orden importa
        estado, jugador = self.env.reset()
        estado = self._juega_el_rival(estado, jugador)
        #el crupier reparte, y si el primero es el rival, que juegue hasta que me toque a mi

        #caso raro, si el rival se retiro antes de yo jugar, asi que no hay nada q aprender
        #pasamos a otra mano
        while self.env.is_over():
            self.manos_sin_decidir = self.manos_sin_decidir + 1
            estado, jugador = self.env.reset()
            estado = self._juega_el_rival(estado, jugador)
        return codificar_estado(estado["raw_obs"]), list(estado["legal_actions"].keys()) #estado[legal actions] es un diccionaria {1:none, 2:none}, solo los importa la accion 1,2
        #devuelve al agente 2 cosas, la tupla, y la lista de acciones legales


    def step(self, accion): #el agente ha decidido , tipo "crupier, yo hago esto"
        estado, jugador = self.env.step(accion) #aplico MI acción
        estado = self._juega_el_rival(estado, jugador)  
        #si la mano ha terminado, se pregunta a crupier cuanto ganó cada uno                           
        if self.env.is_over():
            #gt_payoffs() devuelve [jugador0, jugador1], float convierte decimal a normal
            recompensa = float(self.env.get_payoffs()[self.mi_id]) #para ver en que asiento estaba yo, ya que cambian
            return None, recompensa, True, []
            #devolvemos None(no hay siguiente estado, ya se acabo), al recompensa, True(si, ha terminado) y [], una lista vacia pq no hay acciones
        return codificar_estado(estado['raw_obs']), 0.0, False, list(estado['legal_actions'].keys())
        #si no ha terminado, devolvemos mi nuevo estado, recomopensa 0.0, pues duante la mano no se gana, y False pq no hemos terminado


"""
PREGUNTAS REPASO

1. ¿Por qué el rival está DENTRO del entorno y no es otro agente que aprende?
  
    Ejemplo de los penaltis:
   - Si el portero SIEMPRE se tira a la izquierda (rival fijo), aprendo
     "tira a la derecha" y esa regla me sirve para siempre.
   - Si el portero TAMBIÉN aprende, cuando yo empiezo a tirar a la derecha
     él cambia, y lo que aprendí deja de funcionar. Nunca terminamos de aprender.
   
   Con mi agente pasa lo mismo: la tabla Q apunta cuánto vale cada jugada en
   cada situación. Eso solo sirve si el mundo se comporta SIEMPRE IGUAL, que es
   la condición de un MDP. Con un rival fijo, el rival es como el azar de las
   cartas: sigue siempre las mismas reglas y lo aprendido sigue siendo verdad.
   
   Si el rival aprendiera, el entorno cambiaría todo el rato y ya no sería un MDP.
   -> Frase para la exposición: "El rival tiene una estrategia fija y lo trato
      como parte del entorno. Así el entorno no cambia mientras mi agente aprende
      y el problema es un MDP de un solo agente."

2. ¿Por qué la recompensa es 0 durante la mano y solo al final es distinta de 0?
   
   Las fichas que apuesto durante la mano todavía no las he ganado ni perdido.
   Se deciden al final, cuando alguien se retira (puede ser ya en la 1ª ronda)
   o se enseñan las cartas. Por eso la recompensa es 0 en cada paso y en el
   último es lo que gano o pierdo en total. El agente tiene que aprender que
   sus decisiones del principio influyen en ese resultado final.

3. ¿Qué pasaría si NO cambiara de asiento en cada mano?
   
   El que habla segundo tiene ventaja: ve lo que ha hecho el otro antes de
   decidir. Si el agente jugara siempre desde el mismo asiento, solo aprendería
   a jugar desde esa posición. Alternando, aprende desde las dos.

4. ¿Por qué saltamos las manos en las que el rival se retira antes de que yo juegue?
   
   Porque yo no he tomado ninguna decisión: no hay ningún par (estado, acción)
   que aprender. Además, la mano ya ha terminado y no habría acciones legales
   que devolver al agente.
"""