"""HexBoard implementation with Disjoint Set Union connectivity tracking."""


class DSU:
    """Disjoint Set Union data structure for efficient connectivity."""
    
    def __init__(self, element_count: int):
        self.parent = list(range(element_count))
        self.rank = [0] * element_count

    def find(self, value: int) -> int:
        """Find root with path compression."""
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != root:
            self.parent[value], value = root, self.parent[value]
        return root

    def union(self, first: int, second: int) -> None:
        """Union by rank."""
        first_root = self.find(first)
        second_root = self.find(second)
        if first_root == second_root:
            return
        if self.rank[first_root] < self.rank[second_root]:
            first_root, second_root = second_root, first_root
        self.parent[second_root] = first_root
        if self.rank[first_root] == self.rank[second_root]:
            self.rank[first_root] += 1

    def connected(self, first: int, second: int) -> bool:
        """Check if two elements are in the same set."""
        return self.find(first) == self.find(second)

    def copy(self) -> "DSU":
        """Return a deep copy of this DSU."""
        new_dsu = DSU.__new__(DSU)
        new_dsu.parent = self.parent[:]
        new_dsu.rank = self.rank[:]
        return new_dsu


class HexBoard:
    """Hex game board with connectivity tracking using DSU."""
    
    def __init__(self, size: int):
        """Initialize NxN board with even-r hexagonal layout."""
        self.size = size
        self.board = [[0 for _ in range(size)] for _ in range(size)]
        # Virtual nodes for borders: P1 (left-right), P2 (top-bottom)
        self._border_a = size * size
        self._border_b = size * size + 1
        self._dsu = {1: DSU(size * size + 2), 2: DSU(size * size + 2)}

    def clone(self) -> "HexBoard":
        """Return a deep copy of the current board."""
        new_board = HexBoard.__new__(HexBoard)
        new_board.size = self.size
        new_board.board = [row[:] for row in self.board]
        new_board._border_a = self._border_a
        new_board._border_b = self._border_b
        new_board._dsu = {1: self._dsu[1].copy(), 2: self._dsu[2].copy()}
        return new_board

    def place_piece(self, row: int, col: int, player_id: int) -> bool:
        """Place a piece at (row, col) for player_id if cell is empty."""
        if 0 <= row < self.size and 0 <= col < self.size and self.board[row][col] == 0:
            self.board[row][col] = player_id
            self._update_connectivity(row, col, player_id)
            return True
        return False

    def _cell_index(self, row: int, col: int) -> int:
        """Convert (row, col) to linear cell index."""
        return row * self.size + col

    @staticmethod
    def neighbors(row: int, col: int, size: int) -> list:
        """Return list of (row, col) neighbors in even-r hexagonal layout."""
        if row % 2 == 0:  # even row
            deltas = [(0, 1), (-1, 1), (-1, 0), (0, -1), (1, 0), (1, 1)]
        else:  # odd row
            deltas = [(0, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0)]
        return [(row + dr, col + dc) for dr, dc in deltas]

    def _update_connectivity(self, row: int, col: int, player_id: int) -> None:
        """Update DSU connectivity after placing a piece."""
        cell_index = self._cell_index(row, col)
        player_dsu = self._dsu[player_id]

        # Union with adjacent friendly pieces
        for next_row, next_col in self.neighbors(row, col, self.size):
            if (
                0 <= next_row < self.size
                and 0 <= next_col < self.size
                and self.board[next_row][next_col] == player_id
            ):
                player_dsu.union(cell_index, self._cell_index(next_row, next_col))

        # Union with borders
        if player_id == 1:
            if col == 0:  # left border
                player_dsu.union(cell_index, self._border_a)
            if col == self.size - 1:  # right border
                player_dsu.union(cell_index, self._border_b)
        else:
            if row == 0:  # top border
                player_dsu.union(cell_index, self._border_a)
            if row == self.size - 1:  # bottom border
                player_dsu.union(cell_index, self._border_b)

    def check_connection(self, player_id: int) -> bool:
        """Check if player has connected their two sides."""
        if player_id not in self._dsu:
            raise ValueError("player_id must be 1 or 2")
        return self._dsu[player_id].connected(self._border_a, self._border_b)

    def get_empty_cells(self) -> list:
        """Return list of (row, col) tuples for all empty cells."""
        return [
            (r, c)
            for r in range(self.size)
            for c in range(self.size)
            if self.board[r][c] == 0
        ]

    def is_cell_empty(self, row: int, col: int) -> bool:
        """Check if a specific cell is empty."""
        return 0 <= row < self.size and 0 <= col < self.size and self.board[row][col] == 0

    def get_winner(self) -> int:
        """Return winner ID (1 or 2), or 0 if no winner yet."""
        if self.check_connection(1):
            return 1
        if self.check_connection(2):
            return 2
        return 0
