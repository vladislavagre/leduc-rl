# Formulación del MDP (borrador para la memoria, apartado 2)

- **Agente**: nosotros, un jugador de Leduc Hold'em. El rival tiene una política fija y forma parte del entorno.
- **Estado** s = (mi carta, carta pública o None, mis fichas, fichas del rival).
  Ignoramos el palo porque en Leduc no influye. Las fichas resumen la historia de apuestas.
- **Acciones**: 0 igualar (call), 1 subir (raise), 2 retirarse (fold), 3 pasar (check). En cada estado solo algunas son legales.
- **Recompensa**: 0 en todos los pasos y, al final de la mano, las ciegas ganadas o perdidas (get_payoffs de RLCard).
- **γ = 1**: la mano dura como mucho 4 decisiones nuestras, no hace falta descontar.
- **Fin del episodio**: alguien se retira o se enseñan las cartas tras la segunda ronda. No hay truncamiento (la mano siempre acaba).
- **Asiento**: alternamos la posición en cada mano para aprender a jugar desde las dos.
- **Manos sin decisión**: si el rival habla primero y se retira, la mano se salta (no hay nada que aprender). Por eso el agente aleatorio sale algo negativo (-0.12) en vez de 0.
