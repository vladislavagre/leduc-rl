"""
Baselines: agentes que NO aprenden y que sirven de referencia.
Tienen el mismo método actuar(estado, acciones_legales) que usarán nuestros
agentes de aprendizaje, para poder evaluarlos todos con el mismo código.
"""
import numpy as np


class AgenteAleatorio:
    """Elige una acción legal al azar. Es el mínimo que hay que superar."""
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def actuar(self, estado, acciones_legales):
        return int(self.rng.choice(acciones_legales))


class AgenteReglas:
    """
    Reglas sencillas de póker:
      - Si tengo pareja con la carta pública o tengo una K -> subo (raise).
      - Si tengo una Q -> igualo o paso (call / check).
      - Si tengo una J sin pareja -> paso si puedo; si no, me retiro.
    """
    CALL, RAISE, FOLD, CHECK = 0, 1, 2, 3

    def actuar(self, estado, acciones_legales):
        mano, publica, _, _ = estado
        if mano == publica or mano == 'K':
            preferencias = [self.RAISE, self.CALL, self.CHECK]
        elif mano == 'Q':
            preferencias = [self.CHECK, self.CALL]
        else:
            preferencias = [self.CHECK, self.FOLD]
        for a in preferencias:
            if a in acciones_legales:
                return a
        return acciones_legales[0]
