# Guía de Q-learning paso a paso

Tenla abierta al lado de tu `leduc_rl/qlearning.py`. Primero la idea, luego cada función.

---

## PARTE 1. La idea en 1 minuto

Tu agente NO sabe póker. Aprende como aprenderías tú si nadie te explicara las reglas de estrategia: **jugando muchísimas manos y apuntando qué le ha ido bien y qué mal**.

Para apuntarlo tiene una **libreta** (la tabla Q). Cada fila es una situación (estado) y cada columna una acción. En cada casilla apunta **cuánto cree que va a ganar** si en esa situación hace esa acción.

```
estado                 igualar  subir  retirarse  pasar
('K', None, 1, 2)       0.4     0.9     -0.5       0
('J', None, 2, 4)      -0.8    -1.2     -1.0       0
```

- Al principio TODO vale 0 (no sabe nada).
- Para jugar: mira la fila de su situación y elige la casilla más alta (solo entre acciones legales).
- Para aprender: después de cada jugada, corrige un poco la casilla que ha usado según lo que pasó.

**Eso es todo Q-learning: jugar, mirar qué pasa, corregir la libreta. Repetir 50.000 veces.**

---

## PARTE 2. Una mano de ejemplo, paso a paso, con números

Usamos α = 0,1 (cuánto corrige) y γ = 1 (no descuenta el futuro).

**Paso 1.** Te sale K. Estado `s1 = ('K', None, 1, 2)`. Legales `[0, 1, 2]`.
La libreta en esa fila es `[0, 0, 0, 0]` (nunca lo ha visto). Elige subir (acción 1).

**Paso 2.** El rival iguala. Sale la carta pública: una Q. Nuevo estado `s2 = ('K', 'Q', 4, 4)`. La mano NO ha terminado, recompensa = 0.
→ **Toca aprender del paso 1**:
- ¿Cuánto cree que vale la mejor acción desde `s2`? Mira su fila: `[0, 0, 0, 0]` → lo mejor vale 0.
- objetivo = recompensa + γ · (mejor Q de s2) = 0 + 1 · 0 = **0**
- error = objetivo − Q(s1, subir) = 0 − 0 = 0
- Q(s1, subir) = 0 + 0,1 · 0 = **0** (de momento no cambia nada, normal: aún no sabe nada del futuro)

**Paso 3.** En `s2` el agente pasa (acción 3). El rival pasa. Se enseñan las cartas: tú K, él J. **Ganas +2.** La mano HA terminado.
→ **Toca aprender del paso 2**:
- Ha terminado, no hay estado siguiente → objetivo = recompensa = **+2**
- error = 2 − Q(s2, pasar) = 2 − 0 = 2
- Q(s2, pasar) = 0 + 0,1 · 2 = **0,2**

**¿Y la próxima vez que le salga K y suba?** Cuando llegue otra vez a `s2`, la mejor casilla de `s2` ya vale 0,2. Entonces:
- objetivo para Q(s1, subir) = 0 + 1 · 0,2 = 0,2 → Q(s1, subir) sube un poco.

**Así la recompensa del final "viaja hacia atrás"** mano tras mano, hasta las primeras decisiones. Por eso necesita miles de manos.

---

## PARTE 3. La ecuación (lo que va en `actualizar`)

```
Q(s,a)  ←  Q(s,a)  +  α · [ objetivo − Q(s,a) ]
           ^^^^^^         ^^^^^^^^^^^^^^^^^^^^^
           lo que creía   cuánto me he equivocado (error)
```

El **objetivo** depende de si la mano ha terminado:

| ¿Terminada? | objetivo | Por qué |
|---|---|---|
| Sí | `recompensa` | No hay futuro. Lo que he ganado es todo. |
| No | `recompensa + γ · max Q(s', legales de s')` | La recompensa es 0, pero estoy en un estado nuevo `s'` que vale algo: lo mejor que creo que puedo hacer desde ahí. |

⚠️ **Fíjate**: el `max` es sobre el estado **SIGUIENTE** (`sig_estado`), no sobre el actual. "Lo que valgo ahora = lo que gano + lo que valdré después".

**Qué es cada letra:**
- **α (alpha)**: cuánto corrijo. Se usa en la ÚLTIMA línea (la corrección).
- **γ (gamma)**: cuánto me importa el futuro. Se usa SOLO en el objetivo, multiplicando al max Q del siguiente estado.

---

## PARTE 4. Cada función de tu `qlearning.py`

### `__init__(self, entorno, alpha, gamma, ...)`
**Para qué:** se ejecuta al crear el agente. Guarda los hiperparámetros y crea la libreta vacía.
**Ya está hecho.** Solo entiende:
- `self.q_table = defaultdict(lambda: np.zeros(entorno.num_acciones))` → diccionario que, si le pides un estado nuevo, lo crea con `[0, 0, 0, 0]`.

### `mejor_accion(self, estado, legales)` → devuelve UNA acción
**Para qué:** elegir la acción con el Q más alto, solo entre las legales.
**Ya está hecho** (versión de 4 líneas con `posicion` y `return legales[posicion]`).
Recuerda: `mejores` son POSICIONES dentro de `legales`; hay que traducir con `legales[posicion]`.

### `actuar(self, estado, legales)` → devuelve UNA acción
**Para qué:** lo que usa `jugar()` para evaluar. Siempre la mejor, nunca explora (ε = 0).
**Ya está hecho:** `return self.mejor_accion(estado, legales)`.

### `actualizar(self, estado, accion, recompensa, sig_estado, sig_legales, terminado)` → no devuelve nada, modifica la libreta
**Para qué:** aplicar la ecuación de la Parte 3 a la casilla `(estado, accion)` que acabo de usar.

Qué recibe:
| Variable | Qué es | Ejemplo |
|---|---|---|
| `estado` | dónde estaba ANTES de actuar | `('K', None, 1, 2)` |
| `accion` | lo que hice | `1` (subir) |
| `recompensa` | lo que me dio el entorno | `0.0` (o al final, `2.0`) |
| `sig_estado` | dónde estoy AHORA | `('K', 'Q', 4, 4)` o `None` si terminó |
| `sig_legales` | qué puedo hacer AHORA | `[0, 1, 2]` o `[]` si terminó |
| `terminado` | ¿se acabó la mano? | `True` / `False` |

Qué escribir (3 líneas clave):
1. Si terminado: `objetivo = recompensa`
2. Si no: `objetivo = recompensa + self.gamma * np.max(self.q_table[sig_estado][sig_legales])`
   - `self.q_table[sig_estado]` = la fila del estado siguiente
   - `[sig_legales]` = solo las casillas de sus acciones legales
   - `np.max(...)` = la más alta
3. `self.q_table[estado][accion] = self.q_table[estado][accion] + self.alpha * error`

### `entrenar(self, n_episodios)` → devuelve la lista de recompensas (una por mano)
**Para qué:** el bucle de aprendizaje.

En castellano:
```
crear el epsilon-greedy
para cada mano:
    empezar la mano (reset)
    mientras no termine:
        si toca explorar → acción legal al azar
        si no            → la mejor según la libreta
        aplicar la acción (step) → me da sig_estado, recompensa, terminado, sig_legales
        APRENDER (actualizar) con lo que acaba de pasar
        avanzar: lo siguiente pasa a ser lo actual
    apuntar lo que gané en esta mano
    bajar epsilon un poco
devolver la lista de lo ganado
```
Huecos:
- Explorar: `accion = np.random.choice(legales)` (igual que tu AgenteAleatorio)
- Explotar: `accion = self.mejor_accion(estado, legales)`

⚠️ **Importante**: `actualizar` se llama SIEMPRE, también en el último paso (cuando `terminado` es True). Es el único paso con recompensa ≠ 0. Si no se aprendiera de él, el agente nunca vería una recompensa y no aprendería nada (era el fallo de la práctica del Taxi).

---

## PARTE 5. Chuleta de errores típicos

| Error | Por qué está mal |
|---|---|
| Usar `self.gamma` en la corrección final | Ahí va `self.alpha` (cuánto corrijo). Gamma solo va en el objetivo. |
| `np.max(self.q_table[estado][accion])` en el objetivo | Hay que mirar el estado SIGUIENTE y sus legales: `self.q_table[sig_estado][sig_legales]` |
| Devolver `np.random.choice(mejores)` sin `legales[...]` | Devuelve una posición, no una acción |
| `break` antes de `actualizar` | No aprende del último paso, que es el único con recompensa |
| `np.max(Q[s'] - Q[s,a])` (fallo del Taxi) | El paréntesis está mal: es `np.max(Q[s']) - Q[s,a]` |
