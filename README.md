# Leduc Hold'em con aprendizaje por refuerzo

Trabajo de Introducción a la IA (UMH, Grado en Ciencia de Datos e IA, 2026/27).

Leduc Hold'em (póker de 6 cartas) formulado como un MDP de un agente frente a un rival fijo, y resuelto con tres métodos tabulares programados a mano: **Q-learning**, **Monte Carlo** y **Double Q-learning** (método no visto en clase, van Hasselt 2010). Se comparan con dos baselines (aleatorio y reglas) contra tres rivales (aleatorio, agresivo y CFR).

La memoria explica el MDP, los métodos y los resultados.

## Instalación

Probado con Python 3.11.9 (Windows) y 3.13 (Linux). Todo funciona en CPU.

    python -m venv venv
    venv\Scripts\activate          # en Linux/Mac: source venv/bin/activate
    python -m pip install --upgrade pip setuptools wheel
    python -m pip install -r requirements.txt

## Reproducir los experimentos de la memoria

Toda la configuración (semillas, número de manos, valores del barrido, rivales) está en `configs/config.yaml`.

1. **Todos los experimentos** (baselines, 3 métodos × 3 rivales × 5 semillas, barrido de α y de ε mínimo). Tarda entre 15 y 25 minutos:

        python experimentos.py

   Guarda los resultados en crudo en `results/resultados.json` y `results/resumen.csv`, y las tablas Q entrenadas en `modelos/`.

2. **Figuras y tabla final** (a partir de los resultados, sin volver a entrenar):

        python figuras.py

   Genera `figures/curvas_aprendizaje.png`, `figures/barridos.png`, `figures/politica_qlearning.png` y `results/tabla_resultados.md`.

3. **Jugar contra el agente entrenado** (ventana con tkinter, que ya viene con Python):

        python mesa_poker.py

## Entrenamientos sueltos (una semilla)

    python entrenar_qlearning.py     # Q-learning contra el rival aleatorio
    python entrenar_mc.py            # Monte Carlo contra el rival aleatorio
    python jugar_yo.py               # jugar en la terminal contra un agente aleatorio

## Estructura

    configs/config.yaml          configuración de todos los experimentos
    leduc_rl/entorno.py          envoltorio de RLCard: el rival juega dentro del entorno (MDP de un agente)
    leduc_rl/agentes_base.py     baselines: agente aleatorio y agente de reglas
    leduc_rl/epsilon_greedy.py   exploración ε-greedy con decaimiento geométrico
    leduc_rl/qlearning.py        Q-learning tabular
    leduc_rl/montecarlo.py       Monte Carlo (α constante), hereda de QLearning
    leduc_rl/double_qlearning.py Double Q-learning, hereda de QLearning
    leduc_rl/rivales.py          los 3 rivales (CFR de RLCard arreglado para NumPy 2)
    leduc_rl/evaluacion.py       evaluación voraz (ε = 0)
    experimentos.py              lanza todos los experimentos
    figuras.py                   genera las figuras y la tabla
    mesa_poker.py                juego interactivo contra el agente
    results/                     resultados en crudo (JSON y CSV)
    figures/                     figuras de la memoria
    modelos/                     tablas Q entrenadas y modelo CFR

## Semillas

Cada experimento se repite con las semillas 0 a 4, que fijan NumPy y el entorno de RLCard. La evaluación usa otra semilla (10000 + semilla) para no evaluar con las mismas cartas del entrenamiento.

## Ejercicios de aprendizaje

Scripts que hice mientras aprendía RLCard y cada pieza del proyecto:

    python explorar_rlcard.py      # una mano paso a paso, para ver qué devuelve RLCard
    python ejercicio_estado.py     # primera versión de codificar_estado
    python ejercicio_agentes.py    # primeros agentes aleatorio y de reglas
    python probar_epsilon.py       # comprobar que epsilon baja como debe

## Uso de IA

Se ha usado el asistente Claude (Anthropic) como apoyo. El detalle está en la memoria, apartado 8.
