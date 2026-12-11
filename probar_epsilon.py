from leduc_rl.epsilon_greedy import EpsilonGreedy

eg = EpsilonGreedy(epsilon_max=1.0, epsilon_min=0.01, total_episodios=1000, porcentaje=0.5)
for mano in range(1000):
    if mano % 100 == 0:                # cada 100 manos...
        print(mano, round(eg.epsilon, 3))   # ...enseña cuánto vale epsilon
    eg.step()