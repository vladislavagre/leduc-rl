"""
Entorno Leduc Hold'em visto como un MDP de UN solo agente.

RLCard trae Leduc como un juego de 2 jugadores. Nosotros queremos la interfaz
de las prácticas (reset() / step()), así que el rival se mete "dentro" del
entorno: cada vez que le toca jugar a él, el entorno lo hace solo y nos
devuelve el siguiente estado en el que nos toca decidir a nosotros.
"""
import rlcard


# Acciones de RLCard: 0 = call (igualar), 1 = raise (subir), 2 = fold (retirarse), 3 = check (pasar)
ACCIONES = ['call', 'raise', 'fold', 'check']


def codificar_estado(raw_obs):
    """
    Convierte la observación de RLCard en una tupla pequeña que sirve de clave
    en la tabla Q.

    Ejemplo: {'hand': 'SJ', 'public_card': None, 'my_chips': 1, 'all_chips': [1, 2]}
             -> ('J', None, 1, 2)

    - Nos quedamos solo con el VALOR de la carta (J, Q, K): el palo no importa
      en Leduc, porque no hay color.
    - Las fichas mías y del rival resumen cómo han ido las apuestas.
    """
    mano = raw_obs['hand'][1]
    publica = raw_obs['public_card'][1] if raw_obs['public_card'] else None
    mis_fichas = raw_obs['my_chips']
    fichas_rival = sum(raw_obs['all_chips']) - mis_fichas
    return (mano, publica, mis_fichas, fichas_rival)


class LeducUnAgente:
    def __init__(self, rival, seed=None, alternar_asiento=True):
        """
        rival: un agente con método eval_step(state) (los de RLCard o los nuestros).
        seed: semilla para que el reparto de cartas sea reproducible.
        alternar_asiento: si True, cambiamos de posición en cada mano. En póker
            importa quién habla primero, así que alternamos para que el agente
            aprenda a jugar desde las dos posiciones.
        """
        self.env = rlcard.make('leduc-holdem', config={'seed': seed})
        self.rival = rival
        self.alternar_asiento = alternar_asiento
        self.mi_id = 0
        self.n_acciones = self.env.num_actions
        self._estado_rlcard = None
        self.manos_sin_decidir = 0

    def _juega_el_rival(self, estado, jugador):
        """Mientras le toque al rival y la mano no haya acabado, juega él."""
        while jugador != self.mi_id and not self.env.is_over():
            accion, _ = self.rival.eval_step(estado)
            # algunos agentes devuelven el nombre ('raise') y otros el número (1)
            if isinstance(accion, str):
                accion = ACCIONES.index(accion)
            estado, jugador = self.env.step(accion)
        return estado

    def reset(self):
        """Empieza una mano nueva. Devuelve (estado, acciones_legales)."""
        if self.alternar_asiento:
            self.mi_id = 1 - self.mi_id
        estado, jugador = self.env.reset()
        estado = self._juega_el_rival(estado, jugador)
        # Caso especial: si el rival habla primero y se retira, la mano acaba
        # sin que nosotros decidamos nada. No hay nada que aprender en esa mano,
        # así que la saltamos y repartimos otra. Lo contamos para la memoria.
        while self.env.is_over():
            self.manos_sin_decidir += 1
            estado, jugador = self.env.reset()
            estado = self._juega_el_rival(estado, jugador)
        self._estado_rlcard = estado
        return codificar_estado(estado['raw_obs']), list(estado['legal_actions'].keys())

    def step(self, accion):
        """
        Aplica NUESTRA acción y deja jugar al rival hasta que nos vuelva a tocar.
        Devuelve (siguiente_estado, recompensa, terminado, acciones_legales).

        La recompensa es 0 en todos los pasos menos en el último, donde es lo
        que hemos ganado o perdido en la mano (en ciegas grandes).
        """
        estado, jugador = self.env.step(accion)
        estado = self._juega_el_rival(estado, jugador)
        if self.env.is_over():
            recompensa = float(self.env.get_payoffs()[self.mi_id])
            return None, recompensa, True, []
        self._estado_rlcard = estado
        return codificar_estado(estado['raw_obs']), 0.0, False, list(estado['legal_actions'].keys())
