#Escribimos la función que crea el estado

import rlcard

env = rlcard.make("leduc-holdem", config={"seed":0})

def codificar_estado(obs):
    mano = obs["hand"][1] #para coger la segunda letra, tipo de SJ la J(el palo "S" no nos importa)
    if obs["public_card"] is None:
        publica = None
    else:
        publica = obs["public_card"][1]

    mis_fichas = obs["my_chips"]
    fichas_rival = sum(obs["all_chips"]) - mis_fichas
    return(mano, publica, mis_fichas, fichas_rival)

estado, jugador = env.reset() #empieza nueva mano y devulve el estado inicial y a quien le toca
print('Lo que da RLCard:', estado['raw_obs']) #diccionario de arriba
print('Nuestro estado:  ', codificar_estado(estado['raw_obs']))
print('Acciones legales:', estado['raw_legal_actions'])
