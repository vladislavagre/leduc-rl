# Chuleta de RLCard (Leduc Hold'em)

Todo lo que el juego te deja usar. Para verlo en vivo: `python explorar_rlcard.py`.

## 1. Crear el juego
```python
import rlcard
env = rlcard.make('leduc-holdem', config={'seed': 0})
```
- `env` = el juego (la mesa de póker con el crupier).
- `seed` = semilla: con la misma semilla se reparten siempre las mismas cartas (reproducible).

## 2. Las 4 funciones del juego que usamos

| Función | Qué hace | Qué devuelve | Ejemplo |
|---|---|---|---|
| `env.reset()` | Reparte una mano nueva | `(estado, jugador)`: lo que ve el jugador al que le toca, y quién es (0 o 1) | `estado, jugador = env.reset()` |
| `env.step(accion)` | El jugador al que le toca hace `accion` (0, 1, 2 o 3) | `(estado, jugador)`: lo que ve el SIGUIENTE jugador, y quién es | `estado, jugador = env.step(1)` |
| `env.is_over()` | Pregunta si la mano ha terminado | `True` o `False` | `if env.is_over():` |
| `env.get_payoffs()` | Al final de la mano, lo que ha ganado cada jugador (en ciegas) | lista `[jugador0, jugador1]` | `[ 1. -1.]` → el 0 gana 1, el 1 pierde 1 |

⚠️ Importante: el `estado` que devuelven `reset()` y `step()` es **lo que ve el jugador al que le toca ahora**, no siempre tú. Por eso hace falta `entorno.py`: para que el rival juegue solo y tú solo veas TUS turnos.

## 3. Qué hay dentro de `estado` (es un diccionario)

| Clave | Ejemplo | Qué es | ¿La usamos? |
|---|---|---|---|
| `estado['raw_obs']` | `{'hand': 'SJ', 'public_card': None, 'all_chips': [1, 2], 'my_chips': 1, ...}` | Lo que ve el jugador, en formato legible | ✅ Sí, para crear nuestra tupla |
| `estado['legal_actions']` | `{0: None, 1: None, 2: None}` | Acciones que puede hacer ahora (en números). Solo nos importan las claves | ✅ Sí, con `list(estado['legal_actions'].keys())` → `[0, 1, 2]` |
| `estado['raw_legal_actions']` | `['call', 'raise', 'fold']` | Lo mismo, pero en texto | Solo para mirar |
| `estado['obs']` | vector de 36 ceros y unos | Lo mismo que raw_obs pero en números (para redes neuronales) | ❌ No |
| `estado['action_record']` | `[(0, 'call'), (1, 'raise')]` | Historial de acciones | ❌ No |

## 4. Qué hay dentro de `estado['raw_obs']`

| Clave | Ejemplo | Significado |
|---|---|---|
| `'hand'` | `'SJ'` | Tu carta: palo (S, H) + valor (J, Q, K) |
| `'public_card'` | `None` o `'HK'` | Carta pública (`None` = aún no ha salido) |
| `'my_chips'` | `1` | Fichas que has puesto tú |
| `'all_chips'` | `[1, 2]` | Fichas de los dos jugadores |
| `'current_player'` | `0` | A quién le toca |

## 5. Las acciones (números)
| Número | Nombre | Significado |
|---|---|---|
| 0 | call | Igualar |
| 1 | raise | Subir |
| 2 | fold | Retirarse |
| 3 | check | Pasar |

## 6. Trucos para descubrir variables tú solo
- `print(x)` → ver qué vale algo.
- `print(type(x))` → ver de qué tipo es (`int` número, `str` texto, `dict` diccionario, `list` lista).
- `print(x.keys())` → ver qué claves tiene un diccionario.


