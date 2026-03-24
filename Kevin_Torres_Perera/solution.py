"""SmartPlayer: AI for Hex using PUCT-MCTS with bridge heuristics."""

from __future__ import annotations
import math
import random
import threading
import time
import concurrent.futures
import heapq
from typing import Tuple, List
from collections import namedtuple

from player import Player
from board import HexBoard

# ── Configuration ────────────────────────────────────
TIME_LIMIT = 4.7
NUM_THREADS = 10
CPUCT = 0.8

# ── Bridge Heuristics ────────────────────────────────

Bridge = namedtuple('Bridge', ['cell_a', 'cell_b', 'carriers'])


def _get_neighbors_evenr(row: int, col: int, size: int) -> List[Tuple[int, int]]:
    """Get hexagonal neighbors in even-r layout without depending on board methods."""
    if row % 2 == 0:  # even row
        deltas = [(0, 1), (-1, 1), (-1, 0), (0, -1), (1, 0), (1, 1)]
    else:  # odd row
        deltas = [(0, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0)]
    return [(row + dr, col + dc) for dr, dc in deltas
            if 0 <= row + dr < size and 0 <= col + dc < size]


def find_bridges(board: HexBoard, player_id: int) -> List[Bridge]:
    """Find all bridges (virtual connections) for player_id."""
    size = board.size
    owned = set()
    for r in range(size):
        for c in range(size):
            if board.board[r][c] == player_id:
                owned.add((r, c))

    nbr_cache = {}

    def _nbrs(rc):
        if rc not in nbr_cache:
            nbr_cache[rc] = set(_get_neighbors_evenr(rc[0], rc[1], size))
        return nbr_cache[rc]

    bridges = []
    seen_pairs = set()

    for a in owned:
        a_nbrs = _nbrs(a)
        for mid in a_nbrs:
            if mid in owned:
                continue
            for b in _nbrs(mid):
                if b == a or b not in owned:
                    continue
                pair = (min(a, b), max(a, b))
                if pair in seen_pairs:
                    continue
                mutual_empty = [
                    n for n in a_nbrs
                    if n in _nbrs(b) and board.board[n[0]][n[1]] == 0
                ]
                if len(mutual_empty) == 2:
                    seen_pairs.add(pair)
                    bridges.append(
                        Bridge(pair[0], pair[1], (mutual_empty[0], mutual_empty[1]))
                    )
    return bridges


def build_bridge_map(board: HexBoard, player_id: int) -> dict:
    """Return dict mapping each carrier cell to list of (other_carrier, bridge)."""
    bmap = {}
    for br in find_bridges(board, player_id):
        c0, c1 = br.carriers
        bmap.setdefault(c0, []).append((c1, br))
        bmap.setdefault(c1, []).append((c0, br))
    return bmap


# Virtual distance nodes (singleton markers)
_SOURCE = (-1, -1)
_SINK = (-2, -2)


def virtual_distance(board: HexBoard, player_id: int) -> float:
    """Shortest virtual path from source edge to sink edge for player_id.
    
    Graph weights:
      - owned → adjacent owned: 0
      - owned → bridge partner: 0.5 (carrier pair is unblockable)
      - owned → adjacent empty: 1
      - empty → adjacent empty: 2
      - edge virtual nodes connect with same logic
    """
    size = board.size
    INF = float('inf')

    # Gather bridge set for quick lookup: (cellA, cellB) -> cost 0.5
    bridge_adj = {}  # cell -> [(partner, cost)]
    for br in find_bridges(board, player_id):
        bridge_adj.setdefault(br.cell_a, []).append((br.cell_b, 0.5))
        bridge_adj.setdefault(br.cell_b, []).append((br.cell_a, 0.5))

    # Build adjacency on-the-fly inside Dijkstra to save memory
    def _edge_cost(a, b):
        va = board.board[a[0]][a[1]]
        vb = board.board[b[0]][b[1]]
        if va == player_id and vb == player_id:
            return 0
        if va == player_id and vb == 0:
            return 1
        if va == 0 and vb == player_id:
            return 1
        if va == 0 and vb == 0:
            return 2
        return INF  # opponent stone blocks

    # Source / sink border cells
    if player_id == 1:
        src_cells = [(r, 0) for r in range(size)]
        snk_cells = [(r, size - 1) for r in range(size)]
    else:
        src_cells = [(0, c) for c in range(size)]
        snk_cells = [(size - 1, c) for c in range(size)]

    dist = {_SOURCE: 0}
    heap = [(0.0, _SOURCE)]

    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, INF):
            continue
        if u == _SINK:
            return d

        neighbours = []

        if u == _SOURCE:
            for sc in src_cells:
                v = board.board[sc[0]][sc[1]]
                cost = 0 if v == player_id else (1 if v == 0 else INF)
                neighbours.append((sc, cost))
        else:
            # Regular hex neighbours
            for nb in _get_neighbors_evenr(u[0], u[1], size):
                ec = _edge_cost(u, nb)
                if ec < INF:
                    neighbours.append((nb, ec))
            # Bridge neighbours
            for partner, bcost in bridge_adj.get(u, []):
                neighbours.append((partner, bcost))
            # Sink check
            if u in set(snk_cells):
                v = board.board[u[0]][u[1]]
                cost = 0 if v == player_id else (1 if v == 0 else INF)
                neighbours.append((_SINK, cost))

        for nb, w in neighbours:
            nd = d + w
            if nd < dist.get(nb, INF):
                dist[nb] = nd
                heapq.heappush(heap, (nd, nb))

    return INF


def evaluate_position(board: HexBoard, player_id: int) -> float:
    """Heuristic board evaluation using virtual distance.
    
    Returns: opponent_virtual_distance − player_virtual_distance
    Positive value favors player_id. Clamped to [-20, 20].
    """
    my_dist = virtual_distance(board, player_id)
    opp_dist = virtual_distance(board, 3 - player_id)
    raw = opp_dist - my_dist
    return max(-20.0, min(20.0, raw))


# ── MCTS Node ────────────────────────────────────────

class _Node:
    """Node in MCTS tree."""
    __slots__ = ('move', 'parent', 'children', 'wins', 'visits',
                 'next_player', 'prior', 'lock')

    def __init__(self, move=None, parent=None, next_player=1, prior=0.5):
        self.move = move
        self.parent = parent
        self.children = []
        self.wins = 0.0
        self.visits = 0
        self.next_player = next_player
        self.prior = prior
        self.lock = threading.Lock()

    def select_puct(self, c: float):
        """Select best child using PUCT formula."""
        with self.lock:
            if not self.children:
                return None
            sqrt_n = math.sqrt(sum(ch.visits for ch in self.children))
            best = -1.0, None
            for ch in self.children:
                v = 1.0 - (ch.wins / ch.visits) if ch.visits > 0 else 0.6
                u = c * ch.prior * (sqrt_n / (1 + ch.visits))
                if v + u > best[0]:
                    best = v + u, ch
            return best[1]


# ── SmartPlayer ──────────────────────────────────────

class SmartPlayer(Player):
    """AI player using PUCT-MCTS with bridge heuristics."""

    @staticmethod
    def _get_empty_cells(board: HexBoard) -> List[Tuple[int, int]]:
        """Return list of empty cells using only guaranteed board interface."""
        empty = []
        for r in range(board.size):
            for c in range(board.size):
                if board.board[r][c] == 0:
                    empty.append((r, c))
        return empty

    @staticmethod
    def _get_winner(board: HexBoard) -> int:
        """Return winner ID (1 or 2), or 0 if no winner yet."""
        if board.check_connection(1):
            return 1
        if board.check_connection(2):
            return 2
        return 0

    def play(self, board: HexBoard) -> Tuple[int, int]:
        """Return best move (row, col) for current position."""
        empty = self._get_empty_cells(board)
        if not empty:
            return -1, -1

        # Layer 1: Immediate Win/Block
        for m in empty:
            s1 = board.clone()
            if s1.place_piece(m[0], m[1], self.player_id):
                if s1.check_connection(self.player_id):
                    return m
            s2 = board.clone()
            if s2.place_piece(m[0], m[1], 3 - self.player_id):
                if s2.check_connection(3 - self.player_id):
                    return m

        # Layer 2: Opening Book
        if len(empty) == board.size * board.size:
            return (board.size // 2, board.size // 2)

        # Layer 3: Heuristic Prior Generation
        candidates = sorted(
            empty,
            key=lambda m: (m[0] - board.size / 2) ** 2 + (m[1] - board.size / 2) ** 2,
        )[:min(25, len(empty))]

        priors = {}

        def _get_prob(mv):
            temp_brd = board.clone()
            temp_brd.place_piece(mv[0], mv[1], self.player_id)
            score = evaluate_position(temp_brd, 1)
            prob = 0.1 + 0.8 * ((score + 20) / 40.0)
            return mv, (prob if self.player_id == 1 else (1.0 - prob))

        with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_THREADS) as pool:
            futures = [pool.submit(_get_prob, m) for m in candidates]
            for f in concurrent.futures.as_completed(futures):
                m, p = f.result()
                priors[m] = p

        # Layer 4: PUCT-MCTS Search
        return self._puct_search(board, priors)

    def _puct_search(self, board: HexBoard, priors: dict):
        """Execute parallel MCTS with PUCT selection."""
        root = _Node(next_player=self.player_id)
        stop = threading.Event()

        def _worker():
            while not stop.is_set():
                sim = board.clone()
                node = root
                path = [node]

                # Selection: descend PUCT tree
                while (node.children and
                       len(node.children) == len(self._get_empty_cells(sim))):
                    node = node.select_puct(CPUCT)
                    if not node:
                        break
                    sim.place_piece(node.move[0], node.move[1],
                                   3 - node.next_player)
                    path.append(node)

                # Expansion: add best untried move
                legal = self._get_empty_cells(sim)
                winner = self._get_winner(sim)
                if legal and winner == 0:
                    with node.lock:
                        untried = [
                            m for m in legal
                            if m not in {c.move for c in node.children}
                        ]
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

                # Simulation: fast rollout
                winner = self._fast_rollout(sim, node.next_player)

                # Backpropagation
                for nd in reversed(path):
                    with nd.lock:
                        nd.visits += 1
                        if winner == nd.next_player:
                            nd.wins += 1.0

        threads = [
            threading.Thread(target=_worker, daemon=True)
            for _ in range(NUM_THREADS)
        ]
        for t in threads:
            t.start()
        time.sleep(max(0.1, TIME_LIMIT - 0.2))
        stop.set()
        for t in threads:
            t.join()

        if not root.children:
            return random.choice(self._get_empty_cells(board))
        return max(root.children, key=lambda c: c.visits).move

    def _fast_rollout(self, board: HexBoard, p: int) -> int:
        """Random playout until game ends."""
        # Get all empty cells first
        empty = []
        for r in range(board.size):
            for c in range(board.size):
                if board.board[r][c] == 0:
                    empty.append((r, c))
        
        random.shuffle(empty)
        for m in empty:
            if board.place_piece(m[0], m[1], p):
                if board.check_connection(p):
                    return p
                p = 3 - p
        return 0
