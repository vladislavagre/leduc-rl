"""
EXPERIMENTOS
Qué hace este archivo, en orden:
  1. Lee la configuración de configs/config.yaml
  2. Baselines: mide el agente aleatorio y el de reglas contra cada rival
  3. Experimento 1: entrena Q-learning, Monte Carlo y Double Q contra los 3 rivales,
     con 5 semillas cada uno
  4. Experimento 2: barrido de alpha (Q-learning vs rival aleatorio, 5 semillas por valor)
  5. Experimento 3: barrido de epsilon_min (igual)
  6. Guarda TODO en results/resultados.json (datos crudos) y results/resumen.csv
  7. Guarda la libreta Q de Q-learning (semilla 0) contra cada rival en modelos/,
     para poder jugar contra ella después

Cada ejecución = entrenar con epsilon-greedy + evaluar en modo voraz (epsilon = 0)
con OTRA semilla, para no evaluar con las mismas cartas con las que entrenó.

Se ejecuta con:   python experimentos.py
Tarda unos 10-20 minutos (son unas 120 ejecuciones de 50.000 manos).
"""
import json
import os
import pickle
import time

import numpy as np
import yaml

from leduc_rl.entorno import LeducUnAgente
from leduc_rl.agentes_base import AgenteAleatorio, AgenteReglas
from leduc_rl.evaluacion import jugar
from leduc_rl.qlearning import QLearning
from leduc_rl.montecarlo import MonteCarlo
from leduc_rl.double_qlearning import DoubleQLearning
from leduc_rl.rivales import crear_rival

#Diccionario "nombre en el YAML" ,clase de Python
METODOS = {'qlearning': QLearning, 'montecarlo': MonteCarlo, 'doubleq': DoubleQLearning}


def curva_por_bloques(recompensas, bloque):
    """De 50.000 recompensas (una por mano) saca 50 medias (una por cada bloque de 1000 manos)."""
    r = np.array(recompensas)
    n_bloques = len(r) // bloque
    return r[:n_bloques * bloque].reshape(n_bloques, bloque).mean(axis=1)


def manos_hasta_converger(curva, bloque):
    #Cuántas manos tarda en conseguir el 90 % de su mejora total.
    #mejora total = (nivel final) - (nivel del primer bloque). Sirve aunque los valores sean negativos
    inicio = curva[0]
    final = curva[-5:].mean()
    if final <= inicio:
        return None    # no ha mejorado, no tiene sentido medirlo
    objetivo = inicio + 0.9 * (final - inicio)
    for i, valor in enumerate(curva):
        if valor >= objetivo:
            return (i + 1) * bloque
    return None


def una_ejecucion(cfg, metodo, rival_nombre, semilla, alpha, epsilon_min):
    #Entrena un agente y lo evalúa. Devuelve un diccionario con los resultados y el agente
    #entrenamiento
    np.random.seed(semilla)   #todo lo aleatorio depende de la semilla
    rival = crear_rival(rival_nombre, cfg['cfr_iteraciones'])
    entorno = LeducUnAgente(rival=rival, seed=semilla)
    agente = METODOS[metodo](entorno, alpha=alpha, gamma=cfg['gamma'],
                             epsilon_max=cfg['epsilon_max'], epsilon_min=epsilon_min,
                             porcentaje=cfg['porcentaje'])
    inicio = time.time()
    recompensas = agente.entrenar(cfg['episodios'])
    segundos = time.time() - inicio

    #evaluación voraz con OTRA semilla
    np.random.seed(10000 + semilla)
    entorno_test = LeducUnAgente(rival=rival, seed=10000 + semilla)
    test = jugar(agente, entorno_test, cfg['manos_test'])

    curva = curva_por_bloques(recompensas, cfg['bloque_curva'])
    resultado = {
        'metodo': metodo, 'rival': rival_nombre, 'semilla': semilla,
        'alpha': alpha, 'epsilon_min': epsilon_min,
        'test': float(test),
        'train_ultimas_5000': float(np.mean(recompensas[-5000:])),
        'manos_hasta_converger': manos_hasta_converger(curva, cfg['bloque_curva']),
        'estados': len(agente.q_table),
        'segundos': round(segundos, 1),
        'curva': [round(float(x), 4) for x in curva],
    }
    return resultado, agente


def baselines(cfg):
    #Aleatorio y reglas contra cada rival, con las mismas semillas de test
    filas = []
    for rival_nombre in cfg['rivales']:
        for nombre, agente in [('aleatorio', AgenteAleatorio()), ('reglas', AgenteReglas())]:
            for semilla in cfg['semillas']:
                np.random.seed(10000 + semilla)
                rival = crear_rival(rival_nombre, cfg['cfr_iteraciones'])
                entorno_test = LeducUnAgente(rival=rival, seed=10000 + semilla)
                test = jugar(agente, entorno_test, cfg['manos_test'])
                filas.append({'agente': nombre, 'rival': rival_nombre,
                              'semilla': semilla, 'test': float(test)})
            media = np.mean([f['test'] for f in filas if f['agente'] == nombre and f['rival'] == rival_nombre])
            print(f'  baseline {nombre:9s} vs {rival_nombre:9s}: {media:+.3f}')
    return filas


def guardar_libreta(agente, ruta):
    #Guarda la tabla Q como diccionario normal (estado -> lista de 4 valores).
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    libreta = {estado: [float(v) for v in q] for estado, q in agente.q_table.items()}
    with open(ruta, 'wb') as f:
        pickle.dump(libreta, f)


def main():
    with open('configs/config.yaml', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    os.makedirs('results', exist_ok=True)
    todo = {'config': cfg, 'baselines': [], 'comparacion': [], 'barrido_alpha': [], 'barrido_epsilon': []}

    print('1) Baselines')
    todo['baselines'] = baselines(cfg)

    print('2) Comparación de métodos (5 semillas cada uno)')
    for rival_nombre in cfg['rivales']:
        for metodo in cfg['metodos']:
            for semilla in cfg['semillas']:
                res, agente = una_ejecucion(cfg, metodo, rival_nombre, semilla, cfg['alpha'], cfg['epsilon_min'])
                todo['comparacion'].append(res)
                if metodo == 'qlearning' and semilla == 0:
                    guardar_libreta(agente, f'modelos/qlearning_{rival_nombre}.pkl')
            tests = [r['test'] for r in todo['comparacion'] if r['metodo'] == metodo and r['rival'] == rival_nombre]
            print(f'  {metodo:10s} vs {rival_nombre:9s}: {np.mean(tests):+.3f} ± {np.std(tests):.3f}')

    b = cfg['barrido']
    print('3) Barrido de alpha')
    for alpha in b['alpha']:
        for semilla in cfg['semillas']:
            res, _ = una_ejecucion(cfg, b['metodo'], b['rival'], semilla, alpha, cfg['epsilon_min'])
            todo['barrido_alpha'].append(res)
        tests = [r['test'] for r in todo['barrido_alpha'] if r['alpha'] == alpha]
        print(f'  alpha={alpha:<5}: {np.mean(tests):+.3f} ± {np.std(tests):.3f}')

    print('4) Barrido de epsilon_min')
    for eps in b['epsilon_min']:
        for semilla in cfg['semillas']:
            res, _ = una_ejecucion(cfg, b['metodo'], b['rival'], semilla, cfg['alpha'], eps)
            todo['barrido_epsilon'].append(res)
        tests = [r['test'] for r in todo['barrido_epsilon'] if r['epsilon_min'] == eps]
        print(f'  epsilon_min={eps:<5}: {np.mean(tests):+.3f} ± {np.std(tests):.3f}')

    with open('results/resultados.json', 'w', encoding='utf-8') as f:
        json.dump(todo, f, indent=1)

    #Resumen en CSV (una fila por ejecución, sin la curva) para mirarlo en Excel
    with open('results/resumen.csv', 'w', encoding='utf-8') as f:
        f.write('experimento,metodo,rival,semilla,alpha,epsilon_min,test,train_ultimas_5000,manos_hasta_converger,estados,segundos\n')
        for exp in ['comparacion', 'barrido_alpha', 'barrido_epsilon']:
            for r in todo[exp]:
                f.write(f"{exp},{r['metodo']},{r['rival']},{r['semilla']},{r['alpha']},{r['epsilon_min']},"
                        f"{r['test']:.4f},{r['train_ultimas_5000']:.4f},{r['manos_hasta_converger']},"
                        f"{r['estados']},{r['segundos']}\n")
        for r in todo['baselines']:
            f.write(f"baseline,{r['agente']},{r['rival']},{r['semilla']},,,{r['test']:.4f},,,,\n")
    print('Guardado en results/resultados.json y results/resumen.csv')


if __name__ == '__main__':
    main()
