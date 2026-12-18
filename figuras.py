"""
FIGURAS

Lee results/resultados.json (lo crea experimentos.py) y dibuja:
  1. figures/curvas_aprendizaje.png  -> cómo aprende cada método contra cada rival
  2. figures/barridos.png            -> qué pasa al cambiar alpha y epsilon_min
  3. figures/politica_qlearning.png  -> qué ha aprendido Q-learning (1ª ronda, rival aleatorio)
  4. results/tabla_resultados.md     -> tabla final media ± desviación (para pegar en la memoria)

Se ejecuta con:   python figuras.py     (después de experimentos.py)
"""
import json
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

COLORES = {'qlearning': '#257de0', 'montecarlo': '#f47230', 'doubleq': '#00b894'}
NOMBRES = {'qlearning': 'Q-learning', 'montecarlo': 'Monte Carlo', 'doubleq': 'Double Q-learning'}
RIVALES = {'aleatorio': 'Rival aleatorio', 'agresivo': 'Rival agresivo (reglas)', 'cfr': 'Rival CFR (casi Nash)'}
GRIS_TEXTO = '#666666'

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#999999', 'axes.labelcolor': '#191919',
                     'xtick.color': GRIS_TEXTO, 'ytick.color': GRIS_TEXTO,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.8})


def media_std(filas):
    valores = [f['test'] for f in filas]
    return np.mean(valores), np.std(valores)


def figura_curvas(datos, cfg):
    rivales = cfg['rivales']
    fig, ejes = plt.subplots(1, len(rivales), figsize=(5 * len(rivales), 4))
    for eje, rival in zip(ejes, rivales):
        for metodo in cfg['metodos']:
            curvas = np.array([r['curva'] for r in datos['comparacion']
                               if r['metodo'] == metodo and r['rival'] == rival])
            x = (np.arange(curvas.shape[1]) + 1) * cfg['bloque_curva']
            media, std = curvas.mean(axis=0), curvas.std(axis=0)
            eje.plot(x, media, color=COLORES[metodo], linewidth=2, label=NOMBRES[metodo])
            eje.fill_between(x, media - std, media + std, color=COLORES[metodo], alpha=0.15, linewidth=0)
        # baselines como líneas horizontales
        for agente, estilo in [('reglas', '--'), ('aleatorio', ':')]:
            m, _ = media_std([b for b in datos['baselines'] if b['agente'] == agente and b['rival'] == rival])
            eje.axhline(m, color=GRIS_TEXTO, linestyle=estilo, linewidth=1.5)
            eje.annotate(f'{agente} ({m:+.2f})', xy=(x[-1], m), xytext=(-4, -3), textcoords='offset points',
                         ha='right', va='top', fontsize=8, color=GRIS_TEXTO)
        eje.set_title(RIVALES[rival])
        eje.set_xlabel('Manos de entrenamiento')
        eje.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{int(v/1000)}k'))
    ejes[0].set_ylabel('Ganancia media por mano (ciegas)\n(media de 1000 manos, ε-greedy)')
    manejadores, etiquetas = ejes[0].get_legend_handles_labels()
    fig.legend(manejadores, etiquetas, loc='lower center', ncol=3, frameon=False)
    fig.suptitle('Curvas de aprendizaje (media ± desviación de 5 semillas)', fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig('figures/curvas_aprendizaje.png', dpi=150)
    plt.close(fig)


def figura_barridos(datos, cfg):
    fig, ejes = plt.subplots(2, 2, figsize=(10, 7))
    for col, (clave, parametro, titulo) in enumerate([('barrido_alpha', 'alpha', 'α (tasa de aprendizaje)'),
                                                       ('barrido_epsilon', 'epsilon_min', 'ε mínimo (exploración final)')]):
        valores = cfg['barrido'][parametro]
        posiciones = np.arange(len(valores))           # equiespaciados para que se lean bien
        tests = [[r['test'] for r in datos[clave] if r[parametro] == v] for v in valores]
        manos = [[r['manos_hasta_converger'] for r in datos[clave]
                  if r[parametro] == v and r['manos_hasta_converger'] is not None] for v in valores]

        arriba = ejes[0][col]
        arriba.errorbar(posiciones, [np.mean(t) for t in tests], yerr=[np.std(t) for t in tests],
                        color=COLORES['qlearning'], marker='o', markersize=7, linewidth=2, capsize=4)
        arriba.set_title(f'Barrido de {titulo}')
        arriba.set_ylabel('Ganancia en test (voraz)')
        abajo = ejes[1][col]
        abajo.errorbar(posiciones, [np.mean(m) if m else np.nan for m in manos],
                       yerr=[np.std(m) if m else 0 for m in manos],
                       color=COLORES['qlearning'], marker='o', markersize=7, linewidth=2, capsize=4)
        abajo.set_ylabel('Manos hasta el 90 % de su mejora')
        abajo.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{int(v/1000)}k'))
        for i, m in enumerate(manos):
            if not m:    # si no mejora nada, no se puede medir la velocidad
                abajo.annotate('no\nmejora', xy=(posiciones[i], 0.5), xycoords=('data', 'axes fraction'),
                               ha='center', va='center', fontsize=8, color=GRIS_TEXTO)
        for eje in (arriba, abajo):
            eje.set_xticks(posiciones, [str(v) for v in valores])
            eje.set_xlim(-0.4, len(valores) - 0.6)
        abajo.set_xlabel(titulo)
    fig.suptitle('Q-learning contra el rival aleatorio (media ± desviación de 5 semillas)', fontsize=12)
    fig.tight_layout()
    fig.savefig('figures/barridos.png', dpi=150)
    plt.close(fig)


def figura_politica():
    with open('modelos/qlearning_aleatorio.pkl', 'rb') as f:
        libreta = pickle.load(f)
    acciones = ['Igualar', 'Subir', 'Retirarse', 'Pasar']
    # solo estados de la 1ª ronda (carta pública = None), ordenados por carta y fichas
    orden = {'J': 0, 'Q': 1, 'K': 2}
    estados = sorted([e for e in libreta if e[1] is None], key=lambda e: (orden[e[0]], e[2], e[3]))
    matriz = np.array([libreta[e] for e in estados])
    mostrar = np.where(matriz == 0, np.nan, matriz)    # 0 exacto = acción que nunca se pudo hacer (ilegal)

    fig, eje = plt.subplots(figsize=(6.5, 0.45 * len(estados) + 1.5))
    eje.grid(False)
    limite = np.nanmax(np.abs(mostrar))
    imagen = eje.imshow(mostrar, cmap='RdBu', norm=TwoSlopeNorm(0, -limite, limite), aspect='auto')
    for i, fila in enumerate(mostrar):
        mejor = np.nanargmax(fila)
        for j, valor in enumerate(fila):
            if np.isnan(valor):
                eje.text(j, i, '–', ha='center', va='center', color='#999999')
            else:
                eje.text(j, i, f'{valor:+.2f}', ha='center', va='center', fontsize=8,
                         fontweight='bold' if j == mejor else 'normal',
                         color='white' if abs(valor) > 0.6 * limite else '#191919')
        eje.add_patch(plt.Rectangle((mejor - 0.5, i - 0.5), 1, 1, fill=False, edgecolor='#191919', linewidth=1.5))
    eje.set_xticks(range(4), acciones)
    eje.set_yticks(range(len(estados)), [f'carta {e[0]} · yo {e[2]} · rival {e[3]}' for e in estados])
    eje.set_title('Lo que ha aprendido Q-learning (1ª ronda, rival aleatorio)\nValor Q de cada acción; recuadro = la que elige')
    fig.colorbar(imagen, ax=eje, label='Q (ciegas esperadas)', shrink=0.6)
    fig.tight_layout()
    fig.savefig('figures/politica_qlearning.png', dpi=150)
    plt.close(fig)


def tabla(datos, cfg):
    lineas = ['| Agente | ' + ' | '.join(RIVALES[r] for r in cfg['rivales']) + ' |',
              '|---|' + '---|' * len(cfg['rivales'])]
    for agente in ['aleatorio', 'reglas']:
        celdas = []
        for rival in cfg['rivales']:
            m, s = media_std([b for b in datos['baselines'] if b['agente'] == agente and b['rival'] == rival])
            celdas.append(f'{m:+.3f} ± {s:.3f}')
        lineas.append(f'| Baseline {agente} | ' + ' | '.join(celdas) + ' |')
    for metodo in cfg['metodos']:
        celdas = []
        for rival in cfg['rivales']:
            m, s = media_std([r for r in datos['comparacion'] if r['metodo'] == metodo and r['rival'] == rival])
            celdas.append(f'{m:+.3f} ± {s:.3f}')
        lineas.append(f'| {NOMBRES[metodo]} | ' + ' | '.join(celdas) + ' |')
    texto = ('Ganancia media por mano en test (voraz, 10.000 manos), media ± desviación de 5 semillas\n\n'
             + '\n'.join(lineas) + '\n')
    with open('results/tabla_resultados.md', 'w', encoding='utf-8') as f:
        f.write(texto)
    print(texto)


def main():
    with open('results/resultados.json', encoding='utf-8') as f:
        datos = json.load(f)
    cfg = datos['config']
    os.makedirs('figures', exist_ok=True)
    figura_curvas(datos, cfg)
    figura_barridos(datos, cfg)
    figura_politica()
    tabla(datos, cfg)
    print('Figuras guardadas en figures/')


if __name__ == '__main__':
    main()
