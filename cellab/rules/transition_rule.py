from abc import ABC, abstractmethod
from cellab.core.id_generator import IDGenerator


class TransitionRule(ABC):
    def __init__(self, name: str, rule_id: int | None = None):
        self.rule_id = rule_id if rule_id is not None else IDGenerator.next_id(IDGenerator.CAT_RULE)
        self.name = name

    @abstractmethod
    def apply(self, grid, row: int, col: int, definition) -> int:
        ...

    # ------------------------------------------------------------------
    # Hook-uri apelate de SimulationEngine (implementări implicite)
    # ------------------------------------------------------------------

    def reset(self, seed: int) -> None:
        """Re-inițializează sursa de aleatorism (pentru simulări reproductibile)."""

    def initialize_grid(self, grid, definition) -> None:
        """Pregătește generația 0 (ex. straturi de atribute). Implicit nu face nimic."""

    def compute_next(self, grid, definition):
        """
        Calculează generația următoare. Implicit: actualizare sincronă,
        `apply()` aplicat pe fiecare celulă a stării curente.
        """
        next_grid = grid.clone_for_next_generation()
        for r in range(grid.height):
            for c in range(grid.width):
                next_grid.cells[r][c] = self.apply(grid, r, c, definition)
        return next_grid

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(rule_id={self.rule_id}, name='{self.name}')"
