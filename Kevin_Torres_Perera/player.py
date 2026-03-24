"""Base Player class for Hex game."""


class Player:
    """Abstract base class for Hex players."""
    
    def __init__(self, player_id: int):
        """Initialize player with ID (1 or 2)."""
        self.player_id = player_id

    @property
    def opponent_id(self) -> int:
        """Return opponent's ID."""
        return 3 - self.player_id

    def play(self, board) -> tuple:
        """Return (row, col) for next move. Must be implemented by subclasses."""
        raise NotImplementedError("Implement this method!")
