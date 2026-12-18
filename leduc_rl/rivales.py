"""
Los 3 rivales contra los que entrenamos y evaluamos:
  - aleatorio: RandomAgent de RLCard (juega al azar)
  - agresivo: LeducHoldemRuleAgentV1 de RLCard (reglas fijas, sube mucho)
  - cfr: CFR de RLCard (se acerca a la estrategia de equilibrio de Nash = rival "bueno")
"""
import os
import numpy as np
import rlcard
from rlcard.agents import RandomAgent, CFRAgent
from rlcard.models.leducholdem_rule_models import LeducHoldemRuleAgentV1


class CFRArreglado(CFRAgent):
    def get_state(self, player_id):
        estado = self.env.get_state(player_id)
        return estado['obs'].tobytes(), list(estado['legal_actions'].keys())

    def eval_step(self, state):
        probs = self.action_probs(state['obs'].tobytes(), list(state['legal_actions'].keys()),
                                  self.average_policy)
        accion = np.random.choice(len(probs), p=probs)
        return accion, {}


def crear_cfr(iteraciones, carpeta="modelos/cfr"):
    #Entrena CFR una vez y lo guarda, las siguientes veces solo lo carga.
    env = rlcard.make('leduc-holdem', config={'seed': 0, 'allow_step_back': True})
    agente = CFRArreglado(env, model_path=carpeta)
    if os.path.exists(os.path.join(carpeta, 'average_policy.pkl')):
        agente.load()
    else:
        print(f'Entrenando CFR ({iteraciones} iteraciones, solo la primera vez)...')
        for i in range(iteraciones):
            agente.train()
        agente.save()
    return agente


def crear_rival(nombre, cfr_iteraciones=1000):
    if nombre == 'aleatorio':
        return RandomAgent(num_actions=4)
    if nombre == 'agresivo':
        return LeducHoldemRuleAgentV1()
    if nombre == 'cfr':
        return crear_cfr(cfr_iteraciones)
    raise ValueError(f'Rival desconocido: {nombre}')
