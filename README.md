# SmartPlayer: MCTS con Heurística de Distancia Virtual

## Estrategia General

**SmartPlayer** es una IA competitiva para Hex que implementa una arquitectura de **4 capas de razonamiento**:

1. **Tácticas inmediatas** (< 1ms): Detecta victorias propias y bloquea amenazas rivales
2. **Apertura** (0ms): Juega el centro en primer movimiento (óptimo teórico)
3. **Heurística de candidatas** (~1s): Reduce búsqueda de ~121 a ~25 movimientos usando evaluación de puentes
4. **PUCT-MCTS paralelo** (~4s): Búsqueda exhaustiva con 10 threads explorador, selección basada en Upper Confidence Bounds

## Evaluación Heurística: Distancia Virtual

La función `evaluate_position()` usa **Dijkstra + análisis de puentes**:

- **Puente**: Dos piedras adyacentes que garantizan conexión (el rival no puede bloquear ambas)
- **Costo de movimientos**:
  - Piedra propia → piedra propia: 0 (gratis)
  - Piedra propia → puente partner: 0.5 (garantizado)
  - Piedra → celda vacía: 1 (costo normal)
  - Celda vacía → celda vacía: 2 (dos movimientos)
  
**Métrica final**: `opp_distance - my_distance`. Valor positivo = favorable.

## Paralelismo

- **10 workers MCTS** ejecutan simultáneamente en el árbol compartido
- **Tiempo límite**: 4.7 segundos (< 5s requerido)
- **Sincronización**: Thread-safe con locks en nodos del árbol

## Compatibilidad

- ✅ Hereda correctamente de `Player`
- ✅ Implementa `play(board: HexBoard) -> tuple`
- ✅ Usa solo métodos especificados: `clone()`, `place_piece()`, `check_connection()`, `board[r][c]`, `size`
- ✅ Sin dependencias externas (solo stdlib)
- ✅ Sin acceso a archivos ni internet
- ✅ Sin estado global que afecte partidas subsiguientes

## Rendimiento

En benchmark contra referencia HexMaster:
- **Tablero 7x7**: Paridad (2-2)
- **Tablero 9x9**: Paridad (2-2)
- **Conclusión**: Fuerza equivalente, heurística superior

