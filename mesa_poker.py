"""
MESA DE PÓKER: juega tú (o el profe) contra tu agente entrenado.

- Carga una libreta Q guardada por experimentos.py (carpeta modelos/).
- El agente juega con su política voraz: en cada turno mira su fila de la libreta
  y elige la acción legal con el Q más alto.
- A la derecha se ve "lo que piensa el agente": los valores Q de cada acción
  en su última decisión (así se ve POR QUÉ ha subido o se ha retirado).
- Casilla "modo profe": enseña la carta del agente durante la mano.

Usa tkinter, que ya viene con Python en Windows (no hay que instalar nada).
Se ejecuta con:   python mesa_poker.py
"""
import glob
import os
import pickle
import tkinter as tk

import numpy as np
import rlcard

from leduc_rl.entorno import codificar_estado

NOMBRE = {0: 'Igualar', 1: 'Subir', 2: 'Retirarse', 3: 'Pasar'}
VERBO = {0: 'iguala', 1: 'sube', 2: 'se retira', 3: 'pasa'}
PALO = {'S': '♠', 'H': '♥'}

FIELTRO = '#1f6b45'
FIELTRO_OSCURO = '#164f33'
PANEL = '#191919'
TEXTO = '#efefef'
TEXTO_2 = '#9c9c9c'
AZUL = '#338ced'
NARANJA = '#e76624'


class MesaPoker:
    def __init__(self, raiz):
        self.raiz = raiz
        raiz.title("Leduc Hold'em · Juega contra tu agente")
        raiz.configure(bg=PANEL)
        raiz.resizable(False, False)

        self.env = rlcard.make('leduc-holdem')
        self.agente_id = 1            # en cada mano se cambia de asiento (como al entrenar)
        self.libreta = {}
        self.manos = 0
        self.ganancia_tuya = 0.0
        self.ultima_decision = None   # (legales, valores Q, acción elegida)
        self.modo_profe = tk.BooleanVar(value=False)

        self._construir_ventana()
        self._cargar_modelo()
        self.nueva_mano()

    # ------------------------------------------------------------------ ventana
    def _construir_ventana(self):
        arriba = tk.Frame(self.raiz, bg=PANEL)
        arriba.grid(row=0, column=0, columnspan=2, sticky='we', padx=14, pady=(12, 4))
        tk.Label(arriba, text="LEDUC HOLD'EM", font=('Segoe UI', 18, 'bold'), fg='#f2a600',
                 bg=PANEL).pack(side='left')
        tk.Label(arriba, text='  ·  tú contra tu agente de aprendizaje por refuerzo',
                 font=('Segoe UI', 11), fg=TEXTO_2, bg=PANEL).pack(side='left')

        modelos = sorted(glob.glob(os.path.join('modelos', '*.pkl')))
        self.nombres_modelo = [os.path.basename(m) for m in modelos] or ['(ningún modelo)']
        por_defecto = 'qlearning_aleatorio.pkl' if 'qlearning_aleatorio.pkl' in self.nombres_modelo \
            else self.nombres_modelo[0]
        self.modelo_elegido = tk.StringVar(value=por_defecto)
        menu = tk.OptionMenu(arriba, self.modelo_elegido, *self.nombres_modelo,
                             command=lambda _: (self._cargar_modelo(), self.nueva_mano()))
        menu.configure(bg='#2a2a2a', fg=TEXTO, activebackground='#383838', highlightthickness=0,
                       font=('Segoe UI', 10))
        menu.pack(side='right')
        tk.Label(arriba, text='Agente: ', fg=TEXTO_2, bg=PANEL, font=('Segoe UI', 10)).pack(side='right')

        # mesa
        self.lienzo = tk.Canvas(self.raiz, width=620, height=440, bg=PANEL, highlightthickness=0)
        self.lienzo.grid(row=1, column=0, padx=(14, 8), pady=8)

        # botones de acción
        botones = tk.Frame(self.raiz, bg=PANEL)
        botones.grid(row=2, column=0, pady=(0, 14))
        self.botones = {}
        for accion in [3, 0, 1, 2]:
            b = tk.Button(botones, text=NOMBRE[accion], width=11, font=('Segoe UI', 11, 'bold'),
                          bg='#2a2a2a', fg=TEXTO, activebackground=AZUL, disabledforeground='#555555',
                          relief='flat', command=lambda a=accion: self.juegas_tu(a))
            b.pack(side='left', padx=5)
            self.botones[accion] = b
        self.boton_nueva = tk.Button(botones, text='Nueva mano', width=11, font=('Segoe UI', 11, 'bold'),
                                     bg='#f2a600', fg='#191919', relief='flat', command=self.nueva_mano)
        self.boton_nueva.pack(side='left', padx=(20, 5))

        # panel derecho
        derecha = tk.Frame(self.raiz, bg=PANEL)
        derecha.grid(row=1, column=1, rowspan=2, sticky='n', padx=(8, 14), pady=8)
        tk.Label(derecha, text='Marcador', font=('Segoe UI', 12, 'bold'), fg=TEXTO, bg=PANEL).pack(anchor='w')
        self.marcador = tk.Label(derecha, font=('Consolas', 11), fg=TEXTO, bg=PANEL, justify='left')
        self.marcador.pack(anchor='w', pady=(2, 12))

        tk.Label(derecha, text='Lo que piensa el agente', font=('Segoe UI', 12, 'bold'),
                 fg=TEXTO, bg=PANEL).pack(anchor='w')
        tk.Label(derecha, text='Valor Q de cada acción en su última decisión\n(ganancia que espera, en ciegas)',
                 font=('Segoe UI', 9), fg=TEXTO_2, bg=PANEL, justify='left').pack(anchor='w')
        self.barras = tk.Canvas(derecha, width=300, height=150, bg=PANEL, highlightthickness=0)
        self.barras.pack(anchor='w', pady=(4, 8))

        tk.Checkbutton(derecha, text='Modo profe: ver la carta del agente', variable=self.modo_profe,
                       command=self.dibujar_mesa, fg=TEXTO, bg=PANEL, selectcolor='#2a2a2a',
                       activebackground=PANEL, activeforeground=TEXTO,
                       font=('Segoe UI', 10)).pack(anchor='w', pady=(0, 10))

        tk.Label(derecha, text='Esta mano', font=('Segoe UI', 12, 'bold'), fg=TEXTO, bg=PANEL).pack(anchor='w')
        self.registro = tk.Text(derecha, width=36, height=9, bg='#222222', fg=TEXTO, relief='flat',
                                font=('Segoe UI', 10), wrap='word')
        self.registro.pack(anchor='w', pady=(4, 0))

    def _cargar_modelo(self):
        ruta = os.path.join('modelos', self.modelo_elegido.get())
        if os.path.exists(ruta):
            with open(ruta, 'rb') as f:
                self.libreta = pickle.load(f)
        else:
            self.libreta = {}     # sin modelo: el agente juega al azar

    # ------------------------------------------------------------------ partida
    def nueva_mano(self):
        self.agente_id = 1 - self.agente_id
        self.humano_id = 1 - self.agente_id
        self.ultima_decision = None
        self.mano_terminada = False
        self.registro.delete('1.0', 'end')
        self.boton_nueva.configure(state='disabled')
        _, jugador = self.env.reset()
        empieza = 'Empiezas tú.' if jugador == self.humano_id else 'Empieza el agente.'
        self.escribir(f'Nueva mano. {empieza}')
        self.siguiente_turno(jugador)

    def siguiente_turno(self, jugador):
        self.dibujar_mesa()
        self.dibujar_barras()
        if self.env.is_over():
            self.fin_de_mano()
        elif jugador == self.agente_id:
            self.activar_botones([])
            self.raiz.after(900, self.juega_el_agente)     # pequeña pausa para que se vea
        else:
            legales = list(self.env.get_state(self.humano_id)['legal_actions'].keys())
            self.activar_botones(legales)

    def juegas_tu(self, accion):
        self.escribir(f'Tú: {NOMBRE[accion].lower()}.')
        _, jugador = self.env.step(accion)
        self.siguiente_turno(jugador)

    def juega_el_agente(self):
        estado_rlcard = self.env.get_state(self.agente_id)
        estado = codificar_estado(estado_rlcard['raw_obs'])         # la MISMA tupla que al entrenar
        legales = list(estado_rlcard['legal_actions'].keys())
        if estado in self.libreta:
            valores = np.array(self.libreta[estado])[legales]
            mejores = np.flatnonzero(valores == valores.max())
            accion = legales[np.random.choice(mejores)]
        else:
            valores = None                                           # estado nunca visto: al azar
            accion = int(np.random.choice(legales))
        self.ultima_decision = (legales, valores, accion)
        self.escribir(f'Agente: {VERBO[accion]}.')
        _, jugador = self.env.step(accion)
        self.siguiente_turno(jugador)

    def fin_de_mano(self):
        self.mano_terminada = True
        self.activar_botones([])
        ganancia = float(self.env.get_payoffs()[self.humano_id])
        self.manos += 1
        self.ganancia_tuya += ganancia
        info = self.env.get_perfect_information()
        carta_agente = info['hand_cards'][self.agente_id]
        if ganancia > 0:
            self.escribir(f'¡Ganas {ganancia:+.1f} ciegas! El agente tenía {carta_agente[1]}.')
        elif ganancia < 0:
            self.escribir(f'Pierdes {ganancia:+.1f} ciegas. El agente tenía {carta_agente[1]}.')
        else:
            self.escribir(f'Empate. El agente tenía {carta_agente[1]}.')
        self.dibujar_mesa()
        self.boton_nueva.configure(state='normal')

    # ------------------------------------------------------------------ dibujo
    def activar_botones(self, legales):
        for accion, boton in self.botones.items():
            boton.configure(state='normal' if accion in legales else 'disabled')

    def escribir(self, texto):
        self.registro.insert('end', texto + '\n')
        self.registro.see('end')

    def dibujar_carta(self, x, y, carta, boca_arriba=True, ancho=78, alto=110):
        c = self.lienzo
        if carta is None:
            c.create_rectangle(x, y, x + ancho, y + alto, outline='#4f9a74', width=2, dash=(4, 3))
            return
        if not boca_arriba:
            c.create_rectangle(x, y, x + ancho, y + alto, fill='#7a1f2b', outline='#efefef', width=2)
            c.create_rectangle(x + 7, y + 7, x + ancho - 7, y + alto - 7, outline='#c9a227', width=1)
            c.create_text(x + ancho / 2, y + alto / 2, text='?', fill='#c9a227', font=('Georgia', 26, 'bold'))
            return
        palo, valor = PALO[carta[0]], carta[1]
        color = '#c8102e' if carta[0] == 'H' else '#191919'
        c.create_rectangle(x, y, x + ancho, y + alto, fill='#fbfaf5', outline='#d9d4c5', width=2)
        c.create_text(x + 13, y + 16, text=valor, fill=color, font=('Georgia', 15, 'bold'))
        c.create_text(x + 13, y + 34, text=palo, fill=color, font=('Segoe UI Symbol', 12))
        c.create_text(x + ancho / 2, y + alto / 2 + 6, text=palo, fill=color, font=('Segoe UI Symbol', 34))

    def dibujar_mesa(self):
        c = self.lienzo
        c.delete('all')
        c.create_oval(10, 10, 610, 430, fill=FIELTRO_OSCURO, outline='#5b3a1e', width=10)
        c.create_oval(30, 30, 590, 410, fill=FIELTRO, outline='')
        estado = self.env.get_state(self.humano_id)['raw_obs']
        info = self.env.get_perfect_information()
        fichas = estado['all_chips']

        # agente (arriba)
        ver = self.mano_terminada or self.modo_profe.get()
        c.create_text(310, 48, text='AGENTE', fill=TEXTO, font=('Segoe UI', 11, 'bold'))
        self.dibujar_carta(271, 60, info['hand_cards'][self.agente_id], boca_arriba=ver)
        c.create_text(310, 186, text=f'ha puesto {fichas[self.agente_id]} fichas', fill='#d8eadf',
                      font=('Segoe UI', 10))

        # centro: carta pública y bote
        c.create_text(170, 220, text='Carta pública', fill='#d8eadf', font=('Segoe UI', 10))
        self.dibujar_carta(131, 232, estado['public_card'], ancho=78, alto=110)
        c.create_oval(400, 245, 500, 325, fill='#c9a227', outline='#8a6d12', width=3)
        c.create_text(450, 275, text='BOTE', fill='#3b2d05', font=('Segoe UI', 9, 'bold'))
        c.create_text(450, 297, text=str(sum(fichas)), fill='#191919', font=('Segoe UI', 18, 'bold'))

        # tú (abajo)
        self.dibujar_carta(271, 290, estado['hand'])
        c.create_text(380, 345, text='TÚ', fill=TEXTO, font=('Segoe UI', 11, 'bold'), anchor='w')
        c.create_text(380, 365, text=f'has puesto {fichas[self.humano_id]}', fill='#d8eadf',
                      font=('Segoe UI', 10), anchor='w')
        self.actualizar_marcador()

    def dibujar_barras(self):
        b = self.barras
        b.delete('all')
        if self.ultima_decision is None:
            b.create_text(4, 20, text='Todavía no ha decidido en esta mano.', anchor='w',
                          fill=TEXTO_2, font=('Segoe UI', 10))
            return
        legales, valores, elegida = self.ultima_decision
        if valores is None:
            b.create_text(4, 20, text='Situación que nunca vio al entrenar:\nha elegido al azar.',
                          anchor='w', fill=TEXTO_2, font=('Segoe UI', 10))
            return
        maximo = max(abs(v) for v in valores) or 1
        centro, mitad = 175, 95
        b.create_line(centro, 4, centro, 34 * 4, fill='#555555')
        for fila, accion in enumerate([3, 0, 1, 2]):
            y = 10 + fila * 34
            b.create_text(4, y + 10, text=NOMBRE[accion], anchor='w', fill=TEXTO, font=('Segoe UI', 10))
            if accion not in legales:
                b.create_text(centro + 6, y + 10, text='no se puede', anchor='w', fill='#555555',
                              font=('Segoe UI', 9))
                continue
            v = float(valores[legales.index(accion)])
            largo = mitad * abs(v) / maximo
            color = AZUL if v >= 0 else NARANJA
            x0, x1 = (centro, centro + largo) if v >= 0 else (centro - largo, centro)
            b.create_rectangle(x0, y + 2, x1, y + 18, fill=color, outline='')
            if accion == elegida:
                b.create_rectangle(x0 - 2, y, x1 + 2, y + 20, outline=TEXTO, width=2)
            b.create_text(4, y + 24, text=f'{v:+.2f}' + ('   ← elige esta' if accion == elegida else ''),
                          anchor='w', fill=TEXTO_2, font=('Segoe UI', 8))

    def actualizar_marcador(self):
        media = self.ganancia_tuya / self.manos if self.manos else 0.0
        self.marcador.configure(text=f'Manos jugadas:  {self.manos}\n'
                                     f'Tus ciegas:     {self.ganancia_tuya:+.1f}\n'
                                     f'Agente:         {-self.ganancia_tuya + 0.0:+.1f}\n'
                                     f'Tu media/mano:  {media:+.2f}')


if __name__ == '__main__':
    raiz = tk.Tk()
    MesaPoker(raiz)
    raiz.mainloop()
