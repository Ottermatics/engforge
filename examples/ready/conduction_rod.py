"""Steady conduction along a rod — class 4, a continuum mesh

A rod runs between a hot wall and a cold wall. Cut it into cells: each cell trades heat with the
cell on either side, and in steady state what flows in from the left flows out to the right. Every
cell knows only that about itself. Solving all the cells together gives the temperature along the
rod: a straight line from the hot wall to the cold one.

What changed from today's interface:
- Each cell declares its own unknown (its temperature) and its own balance, heat in = heat out;
  the cells are the members of a collection, and a member's declarations join the problem like
  any component's.
- A cell holds its neighbours in its own slots (`left`, `right`): one cell is held by the
  collection and by both neighbours, so the balance reads them downward, with no `parent` and no
  sideways path.
- Nothing is declared on the rod: the size of the mesh is data.

Ready since S3 (C4, 2026-12-04): a wide collection's members bring their own declarations, under
their path (`cells.cell.0.T`). Before, `rod.solve()()` saw no unknown and every cell stayed at 50 C.
"""

from engforge import System, Component, forge, field, Slot, Solver
from engforge.component_collections import ComponentIterator
from engforge.properties import system_property


@forge
class Node(Component):
    """a point of the rod with a temperature"""

    T: float = field(default=50.0)  # C


@forge
class Wall(Node):
    """an end of the rod, held at its temperature"""


@forge
class Cell(Node):
    """a piece of the rod: the heat in from both sides balances"""

    left: Node = Slot.define(Node)
    right: Node = Slot.define(Node)
    conductance: float = field(default=1.0)  # W/K, to each neighbour

    temperature = Solver.declare_var("T")
    balance = Solver.con_eq("heat_in", "heat_out")

    @system_property
    def heat_in(self) -> float:
        """from the left neighbour"""
        return self.conductance * (self.left.T - self.T)

    @system_property
    def heat_out(self) -> float:
        """to the right neighbour"""
        return self.conductance * (self.T - self.right.T)


@forge
class Cells(ComponentIterator):
    component_type: type = field(default=Cell)


@forge
class Rod(System):
    hot: Wall = Slot.define(Wall)
    cold: Wall = Slot.define(Wall)
    cells: Cells = Slot.define_iterator(Cells, wide=True)


def rod(n: int = 8, T_hot: float = 100.0, T_cold: float = 0.0) -> Rod:
    """n cells between the walls, each holding its neighbours"""
    hot, cold = Wall(T=T_hot), Wall(T=T_cold)
    cells = Cells()
    cells.extend(Cell(left=hot, right=cold) for _ in range(n))
    for i, cell in enumerate(cells):
        cell.left = cells[i - 1] if i > 0 else hot
        cell.right = cells[i + 1] if i < n - 1 else cold
    return Rod(hot=hot, cold=cold, cells=cells)


def profile(r: Rod) -> list:
    """solve the cells together: the temperature of each, hot end first"""
    r.solve()()
    return [cell.T for cell in r.cells]


if __name__ == "__main__":
    for i, T in enumerate(profile(rod())):
        print(f"cell {i}: {T:.9f} C")
