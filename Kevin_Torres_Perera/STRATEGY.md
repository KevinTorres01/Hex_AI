# Estrategia del SmartPlayer — Hex AI

## Índice

1. [El juego de Hex](#el-juego-de-hex)
2. [Visión general del algoritmo](#vision-general-del-algoritmo)
3. [Capa 1 — Jugadas inmediatas](#capa-1--jugadas-inmediatas)
4. [Capa 2 — Libro de apertura](#capa-2--libro-de-apertura)
5. [Capa 3 — Generación de priors](#capa-3--generacion-de-priors)
   - [Selección de candidatos](#seleccion-de-candidatos)
   - [Puentes](#puentes)
   - [Distancia virtual](#distancia-virtual)
   - [Evaluación de posición](#evaluacion-de-posicion)
   - [Conversión a prior](#conversion-a-prior)
6. [Capa 4 — MCTS con PUCT](#capa-4--mcts-con-puct)
   - [El árbol de nodos](#el-arbol-de-nodos)
   - [Los hilos paralelos](#los-hilos-paralelos)
   - [Fase 1: Selección](#fase-1-seleccion)
   - [Fase 2: Expansión](#fase-2-expansion)
   - [Fase 3: Rollout](#fase-3-rollout)
   - [Fase 4: Backpropagation](#fase-4-backpropagation)
   - [Decisión final](#decision-final)
7. [Manejo de concurrencia](#manejo-de-concurrencia)
8. [Parámetros de configuración](#parametros-de-configuracion)

---

## El juego de Hex

Hex se juega en un tablero romboidal de N×N celdas hexagonales. Cada celda tiene exactamente 6 vecinos. El jugador 1 intenta conectar el borde izquierdo con el borde derecho del tablero. El jugador 2 intenta conectar el borde superior con el borde inferior. Los jugadores alternan turnos colocando una ficha en cualquier celda vacía. El primero en conectar sus dos bordes gana.

Hex tiene una propiedad matemática importante: la partida nunca puede terminar en empate. Cuando el tablero está completamente lleno, siempre existe exactamente una cadena conectada que une dos bordes opuestos, y esa cadena pertenece a uno de los dos jugadores. Esta propiedad garantiza que siempre hay un ganador.

Una consecuencia de esta propiedad es que si el jugador A puede ganar colocando en la casilla X, es imposible que el jugador B también pueda ganar colocando en una casilla distinta Y al mismo tiempo. Ambas cadenas ganadoras se cruzarían en el tablero, lo que es geométricamente imposible porque las fichas de cada jugador son distintas y una cadena ganadora solo puede estar formada por fichas del mismo jugador.

---

## Visión general del algoritmo

El SmartPlayer toma decisiones a través de cuatro capas ordenadas. Cada capa solo se activa si la anterior no produjo ninguna jugada. El orden garantiza que nunca se desperdicia tiempo de cómputo en búsqueda compleja cuando existe una respuesta obvia.

```
¿Puedo ganar ahora mismo?             → Capa 1: devuelve esa casilla
¿El rival puede ganar ahora mismo?    → Capa 1: bloquea esa casilla
¿El tablero está vacío?               → Capa 2: juega en el centro
En cualquier otro caso                → Capas 3 y 4: búsqueda completa
```

Las capas 3 y 4 siempre se ejecutan juntas. La capa 3 genera información que la capa 4 utiliza para guiar la búsqueda.

---

## Capa 1 — Jugadas inmediatas

```python
for m in empty:
    s1 = board.clone()
    if s1.place_piece(m[0], m[1], self.player_id):
        if s1.check_connection(self.player_id):
            return m

    s2 = board.clone()
    if s2.place_piece(m[0], m[1], 3 - self.player_id):
        if s2.check_connection(3 - self.player_id):
            return m
```

Para cada casilla vacía, el algoritmo clona el tablero actual para no modificarlo. Coloca la propia ficha en esa casilla del clon y comprueba si eso forma una conexión ganadora. Si la forma, devuelve esa casilla inmediatamente sin hacer ningún otro cálculo.

Si la propia ficha no gana ahí, clona el tablero de nuevo y coloca la ficha del rival en esa misma casilla. Si el rival ganaría ahí, también devuelve esa casilla para bloquearla.

El bucle mezcla ambas comprobaciones para cada casilla en lugar de hacer dos bucles separados. Esto es correcto en Hex porque, como se explicó antes, es imposible que ambos jugadores tengan casillas ganadoras distintas al mismo tiempo. Si el rival puede ganar en la casilla X, tú no puedes ganar en ninguna otra casilla Y, así que nunca se da el caso de que el bucle encuentre primero un bloqueo cuando en realidad podrías ganar en otra casilla.

---

## Capa 2 — Libro de apertura

```python
if len(empty) == board.size * board.size:
    return (board.size // 2, board.size // 2)
```

Si el número de casillas vacías es igual al total de casillas del tablero, el tablero está completamente vacío y es el primer movimiento de la partida. En este caso el algoritmo devuelve directamente la casilla central sin ningún cálculo.

La casilla central es la mejor primera jugada en Hex porque tiene el mayor número de conexiones potenciales hacia todos los bordes del tablero. Una casilla en el borde solo puede contribuir a conexiones en dos direcciones. La casilla central puede contribuir en todas las direcciones, lo que le da el mayor valor estratégico posible al inicio de la partida.

---

## Capa 3 — Generación de priors

Un **prior** es un número entre 0.1 y 0.9 que representa una estimación de lo prometedora que parece una casilla antes de hacer ninguna búsqueda profunda. Los priors se calculan usando una heurística geométrica basada en el concepto de distancia virtual. Luego el MCTS usa estos priors para decidir qué casillas explorar primero.

### Selección de candidatos

```python
candidates = sorted(
    empty,
    key=lambda m: (m[0] - board.size/2)**2 + (m[1] - board.size/2)**2,
)[:min(25, len(empty))]
```

Calcular el prior de todas las casillas vacías sería demasiado costoso porque requiere ejecutar Dijkstra dos veces por casilla. En su lugar, se seleccionan hasta 25 casillas candidatas.

Para cada casilla vacía se calcula su distancia euclidiana al cuadrado hasta el centro geométrico del tablero usando la fórmula `(fila - centro)² + (columna - centro)²`. No se calcula la raíz cuadrada porque solo se necesita ordenar las casillas, no obtener la distancia exacta, y evitar la raíz cuadrada es más rápido. Las 25 casillas con menor distancia al centro son los candidatos.

Las casillas más cercanas al centro tienden a ser más valiosas estratégicamente porque tienen más conexiones posibles hacia todos los bordes. Las casillas de los bordes tienen menos opciones de conectividad. Este criterio es una aproximación rápida y razonable, aunque no tiene en cuenta el estado actual del tablero.

Las casillas que no están entre los 25 candidatos reciben un prior por defecto de 0.1, que es un valor bajo pero no cero, para que el MCTS eventualmente las explore si las mejores opciones resultan ser malas.

### Puentes

Un **puente** es una estructura formada por dos fichas propias que no son adyacentes entre sí pero comparten exactamente dos casillas vacías como vecinos en común. Esas dos casillas se llaman **portadores** del puente.

```
  Ficha A
 /       \
C1       C2    ← portadores (casillas vacías compartidas)
 \       /
  Ficha B
```

La propiedad fundamental del puente es que la conexión entre las dos fichas es prácticamente indestructible. Si el rival coloca su ficha en C1, tú colocas tu ficha en C2, y la conexión entre A y B queda asegurada. Si el rival coloca en C2, tú colocas en C1. En ningún caso el rival puede cortar la conexión en un solo movimiento.

Formalmente, una casilla `m` es un portador del puente entre fichas `a` y `b` si:
- `m` es vecina de `a`
- `m` es vecina de `b`
- `m` está vacía
- Existe exactamente otra casilla `m2` con las mismas tres propiedades

La función `find_bridges` detecta todos los puentes del tablero para un jugador dado recorriendo todas sus fichas y buscando pares que cumplan esta condición.

### Distancia virtual

La **distancia virtual** es una medida de cuánto le falta a un jugador para conectar sus dos bordes, teniendo en cuenta no solo las casillas vacías sino también los puentes existentes.

Se calcula ejecutando el algoritmo de Dijkstra sobre un grafo donde los nodos son las casillas del tablero más dos nodos virtuales: `_SOURCE` (el borde de origen) y `_SINK` (el borde destino). Las aristas del grafo tienen costes distintos según el contenido de las casillas:

| Tipo de conexión | Coste |
|---|---|
| Ficha propia → ficha propia adyacente | 0 |
| Ficha propia → pareja de puente | 0.5 |
| Ficha propia → casilla vacía adyacente | 1 |
| Casilla vacía → casilla vacía adyacente | 2 |
| Cualquier casilla → ficha del rival | ∞ |

**Coste 0** entre fichas propias adyacentes porque ya están conectadas y no requieren ningún movimiento adicional.

**Coste 0.5** para las parejas de puente porque la conexión está prácticamente garantizada. No es 0 porque en casos extremos podría ser interrumpida si el rival juega en ambos portadores en dos turnos consecutivos, pero en la práctica es casi segura.

**Coste 1** de ficha propia a casilla vacía porque se necesita un movimiento para colocar una ficha ahí y extender la conexión.

**Coste 2** entre dos casillas vacías porque se necesitan dos movimientos para conectarlas, uno para cada casilla.

**Coste infinito** para las fichas del rival porque son obstáculos impasables.

El nodo `_SOURCE` conecta con todas las casillas del borde de origen del jugador con coste 0 si ya tienen una ficha propia, o coste 1 si están vacías. El nodo `_SINK` recibe conexiones de todas las casillas del borde destino con los mismos criterios.

Dijkstra encuentra el camino de menor coste desde `_SOURCE` hasta `_SINK`, que es la distancia virtual del jugador al objetivo. Un valor bajo significa que el jugador está cerca de ganar. Un valor alto significa que le falta mucho.

### Evaluación de posición

```python
def evaluate_position(board, player_id):
    my_dist = virtual_distance(board, player_id)
    opp_dist = virtual_distance(board, 3 - player_id)
    raw = opp_dist - my_dist
    return max(-20.0, min(20.0, raw))
```

La evaluación calcula la distancia virtual de ambos jugadores y devuelve la diferencia `distancia_rival - distancia_propia`. Si el resultado es positivo, el jugador evaluado lleva ventaja porque su camino al objetivo es más corto que el del rival. Si es negativo, el rival está más cerca de ganar. El resultado se acota entre -20 y 20 para evitar valores extremos cuando alguna distancia es infinita.

### Conversión a prior

```python
def _get_prob(mv):
    temp_brd = board.clone()
    temp_brd.place_piece(mv[0], mv[1], self.player_id)
    score = evaluate_position(temp_brd, 1)
    prob = 0.1 + 0.8 * ((score + 20) / 40.0)
    return mv, (prob if self.player_id == 1 else (1.0 - prob))
```

Para cada casilla candidata se clona el tablero, se coloca la propia ficha en esa casilla, y se evalúa la posición resultante. La puntuación obtenida, que está entre -20 y 20, se convierte a una probabilidad entre 0.1 y 0.9 mediante la fórmula `0.1 + 0.8 × ((score + 20) / 40)`. Esto mapea -20 a 0.1, 0 a 0.5, y 20 a 0.9.

Este cálculo se hace de forma independiente para cada candidato: cada uno se evalúa en su propio clon del tablero con solo su ficha colocada. No se evalúan combinaciones de varias fichas juntas. El resultado es un diccionario que asigna a cada casilla candidata su prior individual.

Todo esto se ejecuta en paralelo con 10 hilos usando `ThreadPoolExecutor` para aprovechar múltiples núcleos del procesador y no desperdiciar tiempo valioso del límite de 4.7 segundos.

---

## Capa 4 — MCTS con PUCT

MCTS significa Monte Carlo Tree Search. Es un algoritmo de búsqueda que construye un árbol de posibles jugadas de forma incremental, dedicando más iteraciones a las ramas que parecen más prometedoras y menos a las que han demostrado ser malas. PUCT es la fórmula matemática que decide cuánta atención dedicar a cada rama.

### El árbol de nodos

El árbol está formado por objetos `_Node`. Cada nodo representa un estado del tablero después de una secuencia de movimientos. La raíz representa el estado actual del tablero cuando le toca mover a la IA. Los hijos de la raíz representan el tablero después de que la IA haga cada uno de los movimientos posibles. Los hijos de esos hijos representan el tablero después de que el rival responda, y así sucesivamente.

Cada nodo almacena:

```python
self.move        # la casilla que se jugó para llegar a este nodo
self.parent      # el nodo del que proviene
self.children    # lista de nodos hijo (movimientos explorados desde aquí)
self.wins        # suma de victorias acumuladas en simulaciones que pasaron por aquí
self.visits      # número de veces que este nodo fue visitado en total
self.next_player # jugador que tiene el turno en este estado del tablero
self.prior       # estimación heurística de lo buena que es esta jugada
self.lock        # cerrojo para proteger escrituras concurrentes
```

La raíz se crea con `next_player = self.player_id` porque es el turno de la IA. Cada nivel del árbol alterna el jugador con `3 - next_player`, que convierte 1 en 2 y 2 en 1. Así los hijos directos de la raíz tienen `next_player` del rival, los nietos tienen `next_player` de la IA, y así sucesivamente.

El árbol empieza con solo la raíz sin ningún hijo. Se construye incrementalmente durante los 4.5 segundos de búsqueda.

### Los hilos paralelos

Se crean 10 hilos que comparten el mismo árbol en memoria. Todos leen y escriben sobre los mismos nodos simultáneamente. Esto multiplica el número de iteraciones que se pueden hacer en el tiempo disponible. Los cerrojos en cada nodo protegen las operaciones de escritura para que los hilos no se interfieran entre sí.

```python
def _worker():
    while not stop.is_set():
        sim = board.clone()    # tablero independiente para esta iteración
        node = root            # siempre se empieza desde la raíz
        path = [node]          # registro del camino recorrido
        # ... cuatro fases ...
```

Cada iteración empieza clonando el tablero para tener un estado independiente donde simular movimientos sin afectar al tablero real ni a las iteraciones de otros hilos. El `path` registra todos los nodos visitados durante la iteración para poder hacer la backpropagation al final.

### Fase 1: Selección

```python
while (node.children and
       len(node.children) == len(self._get_empty_cells(sim))):
    node = node.select_puct(CPUCT)
    sim.place_piece(node.move[0], node.move[1], 3 - node.next_player)
    path.append(node)
```

La selección baja por el árbol eligiendo en cada nivel el hijo más prometedor. La condición del `while` tiene dos partes. La primera comprueba que el nodo tiene hijos. La segunda comprueba que el número de hijos es igual al número de casillas vacías en ese estado del tablero, lo que significa que todos los movimientos posibles ya han sido explorados al menos una vez y tienen su nodo en el árbol.

Si alguna de las dos condiciones no se cumple, el hilo se detiene en ese nodo para expandirlo. Si las dos se cumplen, el hilo llama a `select_puct` para elegir a cuál hijo bajar, coloca la ficha correspondiente en el tablero clonado, y repite la comprobación desde el hijo elegido.

La selección continúa bajando niveles hasta llegar a un nodo donde algún movimiento no ha sido explorado todavía.

**La fórmula PUCT:**

```python
def select_puct(self, c):
    sqrt_n = math.sqrt(sum(ch.visits for ch in self.children))
    best = -1.0, None
    for ch in self.children:
        v = 1.0 - (ch.wins / ch.visits) if ch.visits > 0 else 0.6
        u = c * ch.prior * (sqrt_n / (1 + ch.visits))
        if v + u > best[0]:
            best = v + u, ch
    return best[1]
```

Para cada hijo se calcula una puntuación compuesta por dos términos.

**Término v — valor histórico:**

```
v = 1 - (wins / visits)
```

Representa qué tan buenos han sido los resultados de las simulaciones que pasaron por este nodo. Usa `1 - wins/visits` en lugar de `wins/visits` porque la perspectiva se invierte en cada nivel del árbol. Si un movimiento fue bueno para el jugador que lo hizo, fue malo para el rival. El nodo padre es evaluado por el rival, así que lo que fue bueno para ti se ve como malo desde la perspectiva del nodo padre. El `1 -` invierte correctamente esta perspectiva.

Cuando un nodo no tiene visitas todavía (`visits = 0`), no se puede calcular la división. En ese caso se asigna el valor provisional `0.6`, que es ligeramente optimista para animar la exploración de nodos nuevos.

**Término u — bonus de exploración:**

```
u = C × prior × (√visitas_totales / (1 + visitas_propias))
```

`C = 0.8` es la constante global de exploración. `prior` es la estimación heurística calculada por Dijkstra. `√visitas_totales` es la raíz cuadrada de la suma de visitas de todos los hijos del nodo padre. `1 + visitas_propias` hace que el bonus sea grande cuando el nodo tiene pocas visitas y pequeño cuando tiene muchas.

El efecto combinado es que al principio, cuando todos los nodos tienen pocas visitas, el término `u` domina y el algoritmo explora primero los nodos con prior alto. Conforme acumula datos reales, el término `v` toma el control y las decisiones se basan en la evidencia de las simulaciones.

La puntuación final es `v + u` y se elige el hijo con la puntuación más alta.

### Fase 2: Expansión

```python
legal = self._get_empty_cells(sim)
winner = self._get_winner(sim)

if legal and winner == 0:
    with node.lock:
        untried = [m for m in legal
                   if m not in {c.move for c in node.children}]
        if untried:
            m = max(untried, key=lambda x: priors.get(x, 0.1))
            sim.place_piece(m[0], m[1], node.next_player)
            child = _Node(
                move=m,
                parent=node,
                next_player=3 - node.next_player,
                prior=priors.get(m, 0.1),
            )
            node.children.append(child)
            node = child
            path.append(node)
```

Primero se comprueba que el juego no ha terminado ya (`winner == 0`) y que quedan casillas vacías (`legal`). Si el juego ya terminó en este estado, no tiene sentido expandir.

Se calcula la lista de movimientos no explorados: casillas vacías que aún no tienen un nodo hijo en el árbol. De esa lista se elige el movimiento con el prior más alto. Las casillas sin prior calculado reciben el valor por defecto de 0.1.

Se crea el nuevo nodo hijo con `next_player` invertido respecto al padre, se añade al árbol, y el hilo actualiza su posición a este nuevo nodo. Solo se expande un nodo por iteración para que el árbol crezca de forma ordenada y cada nodo tenga suficientes visitas para que sus estadísticas sean fiables.

El `with node.lock` protege esta operación. Sin él, dos hilos que lleguen al mismo nodo simultáneamente podrían calcular los mismos movimientos no explorados y crear el mismo hijo dos veces, corrompiendo el árbol.

### Fase 3: Rollout

```python
def _fast_rollout(self, board, p):
    empty = []
    for r in range(board.size):
        for c in range(board.size):
            if board.board[r][c] == 0:
                empty.append((r, c))

    random.shuffle(empty)
    for m in empty:
        board.place_piece(m[0], m[1], p)
        if board.check_connection(p):
            return p
        p = 3 - p
    return 0
```

Desde el nodo recién expandido se simula una partida completa hasta el final. Se recogen todas las casillas vacías del tablero clonado, se barajan en orden aleatorio, y se recorren una por una alternando jugadores. En cada casilla se coloca una ficha y se comprueba si eso forma una conexión ganadora. Si la forma, se devuelve el ID del jugador ganador y la simulación termina.

Esta simulación no usa ninguna heurística. Las fichas se colocan en orden aleatorio sin evaluar qué jugadas son mejores o peores. Es la parte menos inteligente del algoritmo, pero su propósito no es jugar bien una partida sino obtener una estimación estadística de la calidad de la posición.

La justificación es estadística: si se ejecutan miles de simulaciones aleatorias desde una posición, la proporción de victorias de cada jugador converge hacia la calidad real de esa posición. Una posición estructuralmente ventajosa para el jugador A producirá más victorias para A incluso en partidas aleatorias, porque el jugador A ya tiene una estructura de fichas que le acerca más al objetivo.

El rollout modifica directamente el tablero clonado sin hacer otra copia porque su único propósito es obtener el resultado. El estado del tablero después del rollout se descarta completamente.

### Fase 4: Backpropagation

```python
for nd in reversed(path):
    with nd.lock:
        nd.visits += 1
        if winner == nd.next_player:
            nd.wins += 1.0
```

El resultado del rollout (el ID del jugador ganador) se propaga hacia atrás por todos los nodos del camino recorrido durante la selección y expansión. Se recorre en orden inverso, desde el nodo recién expandido hasta la raíz.

En cada nodo se incrementa `visits` en 1 siempre, independientemente del resultado. Se incrementa `wins` en 1 solo cuando el ganador del rollout coincide con `next_player` del nodo, es decir, cuando el jugador que tiene el turno en ese estado del tablero fue quien ganó la simulación. Esto significa que `wins` acumula victorias desde la perspectiva del jugador activo en cada nodo, manteniéndose coherente con el `1 - wins/visits` del término v de PUCT.

El `with nd.lock` protege estas actualizaciones. Sin él, dos hilos que actualicen el mismo nodo simultáneamente podrían perder incrementos porque ambos leerían el mismo valor antes de que el otro terminara de escribir.

### Decisión final

```python
return max(root.children, key=lambda c: c.visits).move
```

Tras 4.5 segundos se activa la señal de parada y todos los hilos terminan. Se recorren los hijos directos de la raíz y se devuelve el movimiento del hijo con mayor número de visitas totales.

Se usa el número de visitas y no el ratio `wins/visits` porque las visitas son una señal más estable. Un nodo con muchas visitas es aquel que PUCT consideró prometedor de forma consistente durante miles de iteraciones, superando repetidamente el balance entre exploración y explotación. Un nodo con pocas visitas pero alto ratio de victorias puede tener ese ratio por haber tenido pocos rollouts con resultados afortunados, no porque la jugada sea realmente buena.

Si por alguna razón el árbol no tiene ningún hijo después del tiempo de búsqueda, se devuelve una casilla aleatoria de las disponibles.

---

## Manejo de concurrencia

Los 10 hilos comparten el mismo árbol en memoria. Esto maximiza la eficiencia porque todos los hilos aportan sus resultados al mismo árbol y todos se benefician del trabajo de los demás. Sin embargo, el acceso simultáneo a la misma memoria genera condiciones de carrera que deben ser controladas.

Una condición de carrera ocurre cuando dos hilos leen el mismo valor, ambos lo modifican, y ambos escriben su resultado, haciendo que una modificación sobreescriba a la otra. Por ejemplo, si `visits = 5` y dos hilos leen ese valor simultáneamente, ambos calculan `5 + 1 = 6`, y ambos escriben 6. El resultado final es 6 cuando debería ser 7.

Para evitar esto, cada nodo tiene un `threading.Lock()`. El operador `with node.lock` garantiza que solo un hilo puede ejecutar el bloque de código protegido a la vez. Si un segundo hilo intenta entrar mientras el primero está dentro, espera hasta que el primero termine.

Los cerrojos se usan en dos lugares: la expansión, para evitar que dos hilos creen el mismo hijo, y la backpropagation, para evitar que las actualizaciones de `wins` y `visits` se pierdan.

La fase de selección no usa cerrojos. Esto significa que un hilo puede leer `wins` y `visits` mientras otro los está actualizando, obteniendo valores ligeramente desactualizados. Este pequeño ruido estadístico es aceptable porque la alternativa sería bloquear el nodo durante la selección, lo que crearía una contención severa ya que la raíz y los nodos superiores son visitados por todos los hilos en todas las iteraciones.

---

## Parámetros de configuración

| Parámetro | Valor | Efecto |
|---|---|---|
| `TIME_LIMIT` | 4.7s | Tiempo total de búsqueda por movimiento. Aumentarlo da más iteraciones pero puede exceder el límite de tiempo del torneo. |
| `NUM_THREADS` | 10 | Número de hilos paralelos. Aumentarlo mejora el rendimiento en máquinas con más núcleos, pero demasiados hilos generan contención en los cerrojos. |
| `CPUCT` | 0.8 | Constante de exploración de PUCT. Valores más altos exploran más ramas distintas. Valores más bajos profundizan más en las mejores ramas conocidas. |

El tiempo efectivo de búsqueda es `TIME_LIMIT - 0.2` segundos porque se reservan 0.2 segundos para que los hilos terminen limpiamente después de la señal de parada.
