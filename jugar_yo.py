import rlcard
from rlcard.agents import RandomAgent
from rlcard.agents import LeducholdemHumanAgent #jugador humano que me pregunta a mi que acciones tomar

#1.Creamos el juego
env = rlcard.make("leduc-holdem")

#2.Decidimos quien juega en cada asiento; yo(0) y rival(1)
#creamos a los jugadores
#env.num_actions es el nmero de acciones que el juego ya sabe,4: igualar,subir,retirarse y pasar
tu = LeducholdemHumanAgent(env.num_actions) 
rival = RandomAgent(num_actions=env.num_actions)
env.set_agents([tu,rival]) #para decir quien decide en cada asiento
#en la lista el orden importa, yo[0] y rival[1]
#set_agents establece a los jugadores

#3.Jugar hasta parar con control+c
while True:
    print("\n===============NUEVA MANO==================")
    trayectorias, resultado = env.run(is_training=False)
    print("Resultado de la mano para ti:", resultado[0])
    print('Cartas de la mano:', env.get_perfect_information()['hand_cards'])
    print('Carta pública:', env.get_perfect_information()['public_card'])

    #env.run() juega mano completa(reparte, pide accioes a jugadores y decide quien gana)
    #is_training=False: no estamos entrenando, solo jugando
    #get_perfect_info() le pide al juego toda la info, incluida la carta oculta del rival
    #SQ mio y HK rival, primera letra es palo y la segunda valor





