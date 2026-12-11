import rlcard

env = rlcard.make('leduc-holdem', config={'seed': 0})

print('=== 1. env.reset(): EMPIEZA UNA MANO ===')
estado, jugador = env.reset()
print('jugador al que le toca:', jugador)
print('estado es un diccionario con estas claves:', list(estado.keys()))
print("estado['raw_obs']        :", estado['raw_obs'])
print("estado['legal_actions']  :", estado['legal_actions'])
print("estado['raw_legal_actions']:", estado['raw_legal_actions'])
print('¿ha acabado la mano? env.is_over():', env.is_over())

print()
print('=== 2. env.step(0): EL JUGADOR', jugador, 'IGUALA (call) ===')
estado, jugador = env.step(0)
print('ahora le toca a:', jugador)
print("estado['raw_obs']        :", estado['raw_obs'])
print('¿ha acabado la mano?', env.is_over())

print()
print('=== 3. env.step(2): EL JUGADOR', jugador, 'SE RETIRA (fold) ===')
estado, jugador = env.step(2)
print('¿ha acabado la mano?', env.is_over())
print('env.get_payoffs() (lo que gana cada jugador):', env.get_payoffs())
