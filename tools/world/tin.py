"""
The ground as triangles: large where it's flat and small where it bends, with no cracks between them, on one grid for the whole map.

Each square of the grid splits into right-angled triangles, and each triangle into two halves, for as long as the ground bends
by more than is allowed there. A split on one side of an edge always forces one on the other, across tile edges too.
"""
import numpy as np

FOLD = .016                   # Metres by which the ground inside a cell may differ from two flat triangles.
HALVINGS = 7                  # A tile's side is this many halvings of its largest square, down to one cell.


def twist(z):
    """How far the middle of each cell is from where two flat triangles would put it, for heights at the cells' corners."""
    return np.abs(z[1:, 1:] + z[:-1, :-1] - z[1:, :-1] - z[:-1, 1:]) / 4


class Tin:
    """`z` holds heights at the corners of cells, rows going north. Its sides are whole numbers of tiles, plus one."""

    def __init__(self, z, allowed):
        self.z, side = z.astype("f8").copy(), 1 << HALVINGS
        rows, cols = z.shape
        if (rows - 1) % side or (cols - 1) % side:
            raise ValueError("the grid isn't a whole number of tiles")
        bend = np.zeros_like(self.z)
        for size, stage in self.levels():
            for r, c, a, b, _ in self.middles(size, stage):
                bend[r, c] = np.abs(self.z[r, c] - (self.z[a] + self.z[b]) / 2) / allowed[r, c]
        self.used = self.supported(bend) > 1
        self.used[side // 2::side, side // 2::side] = True
        for size, stage in self.levels():
            for r, c, a, b, _ in self.middles(size, stage):
                flat = ~self.used[r, c]
                self.z[r[flat], c[flat]] = (self.z[a][flat] + self.z[b][flat]) / 2

        self.untwist()

    def supported(self, need):
        """A triangle can only split if those that it's half of have, so each corner needs whatever the finer ones round it need."""
        rows, cols = need.shape
        for size, stage in reversed(list(self.levels())):
            for r, c, _, _, parents in self.middles(size, stage):
                for pr, pc in parents:
                    inside = (pr >= 0) & (pr < rows) & (pc >= 0) & (pc < cols)
                    np.maximum.at(need, (pr[inside], pc[inside]), need[r, c][inside])
        return need

    def untwist(self):
        """
        Where a fold in the ground runs across a cell, use the smallest triangles there. The heights stay as they are, but whoever
        draws them can then cut that cell finer still.
        """
        folded = twist(self.z) > FOLD
        need = np.zeros_like(self.z)
        for dr in (0, 1):
            for dc in (0, 1):
                r, c = (v + d for v, d in zip(np.nonzero(folded), (dr, dc)))
                # Every corner but the one on the coarser grid.
                fine = (r % 2 == 1) | (c % 2 == 1)
                need[r[fine], c[fine]] = 1
        self.used |= self.supported(need) > 0

    def levels(self):
        for k in range(HALVINGS, 0, -1):
            yield 1 << k, "centre"
            yield 1 << k, "side"

    def middles(self, size, stage):
        """The middles of the long edges that split at one level: rows, columns, the edges' two ends, and the corners they depend on."""
        rows, cols, h = *self.z.shape, size // 2
        if stage == "centre":
            r, c = (v.ravel() for v in np.meshgrid(np.arange(h, rows, size), np.arange(h, cols, size), indexing="ij"))
            # The edge runs from this square's outer corner to the middle of the square it's a quarter of.
            east, north = (c // size) % 2 == 0, (r // size) % 2 == 0
            rising = east == north
            a = (np.where(rising, r - h, r + h), c - h)
            b = (np.where(rising, r + h, r - h), c + h)
            parents = [] if size == 1 << HALVINGS else [(np.where(rising, r + h, r - h), c - h), (np.where(rising, r - h, r + h), c + h)]
            yield r, c, a, b, parents
        else:
            r, c = (v.ravel() for v in np.meshgrid(np.arange(0, rows, size), np.arange(h, cols, size), indexing="ij"))
            yield r, c, (r, c - h), (r, c + h), [(r - h, c), (r + h, c)]
            r, c = (v.ravel() for v in np.meshgrid(np.arange(h, rows, size), np.arange(0, cols, size), indexing="ij"))
            yield r, c, (r - h, c), (r + h, c), [(r, c - h), (r, c + h)]

    def triangles(self, row, col):
        """The triangles of the tile whose south-west corner is at (row, col), as (n, 3, 2) rows and columns, anticlockwise from above."""
        s = 1 << HALVINGS
        middle, corners = (row + s // 2, col + s // 2), [(row, col), (row, col + s), (row + s, col + s), (row + s, col)]
        # The first two corners are the ends of the long edge.
        todo, done = np.array([[corners[i], corners[(i + 1) % 4], middle] for i in range(4)]), []
        while len(todo):
            half = (todo[:, 0] + todo[:, 1]) // 2
            whole = ((todo[:, 0] + todo[:, 1]) % 2).any(1)
            split = ~whole & self.used[half[:, 0], half[:, 1]]
            done.append(todo[~split])
            t, m = todo[split], half[split]
            todo = np.concatenate([np.stack([t[:, 2], t[:, 0], m], 1), np.stack([t[:, 1], t[:, 2], m], 1)])
        return np.concatenate(done)
