import numpy as np 

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.transforms import Bbox

from mapper.filter import CertaintyKalmanFilter


class Grid():
    """[n x m] grid of cells generated from a given polygon of (x,y) pts.
    
        Attributes:
        ----------
        poly
        (xmin, ymin)
        inside_cells
        cells
        (n_cols, n_rows)
        cell_size
        filter
        (cell_cx, cell_cy)
    """
    def __init__(self):
        self.poly = None
        self.xmin, self.ymin = 0, 0
        self.cell_cx, self.cell_cy = None, None
        self.inside_cells, self.cells = None, None
        self.n_cols, self.n_rows = 0, 0
        self.cell_size = 3  # meters

        self.filter = None
        self.visibility_cell_pts = None

    def load_poly(self, poly: np.ndarray):
        self.poly = poly

        ### get size of poly ###
        self.xmin, self.ymin = self.poly.min(axis=0)
        xmax, ymax = self.poly.max(axis=0)
        self.n_cols = int(np.ceil(((xmax - self.xmin) / self.cell_size)))
        self.n_rows = int(np.ceil(((ymax - self.ymin) / self.cell_size)))

        ### get bottom left corner XY values for each cell ###
        xs = self.xmin + np.arange(self.n_cols) * self.cell_size
        ys = self.ymin + np.arange(self.n_rows) * self.cell_size
        XX, YY = np.meshgrid(xs, ys)
        polygon_path = Path(self.poly)

        ### set all cells (inside/outside poly) & filter confidences ###
        self.cells = np.stack([YY, XX], axis=-1)
        self.inside_cells = np.array([
            polygon_path.intersects_bbox(Bbox.from_bounds(x, y, self.cell_size, self.cell_size))
            for x, y in zip(XX.ravel(), YY.ravel())
        ]).reshape(self.n_rows, self.n_cols)
        self.cell_cx = XX + self.cell_size / 2
        self.cell_cy = YY + self.cell_size / 2

        self.filter = CertaintyKalmanFilter((self.n_rows, self.n_cols), R=0.5)

        offsets = (np.arange(3) + 0.5) * self.cell_size / 3
        ox, oy = np.meshgrid(offsets, offsets)
        sub_x = XX[..., None] + ox.ravel()
        sub_y = YY[..., None] + oy.ravel()
        self.visibility_cell_pts = np.stack([sub_x, sub_y], axis=-1)
        self.visibility_cell_pts = np.concatenate(
            [
                self.visibility_cell_pts,
                np.zeros((*self.visibility_cell_pts.shape[:-1], 1))
            ], axis=-1
        )


    def get_cur_cell(self, x, y):
        """Get mapped cell row, col from world x, y."""
        gx, gy = x - self.xmin, y - self.ymin
        col = int(gx // self.cell_size)
        row = int(gy // self.cell_size)
        valid = 0 <= row < self.n_rows and 0 <= col < self.n_cols
        return row, col, valid

    def cell_to_ned(self, row, col):
        """Center of cell (row, col) in NED."""
        x = self.xmin + (col + 0.5) * self.cell_size
        y = self.ymin + (row + 0.5) * self.cell_size
        return x, y

    def plot_to_file(self):
        """Plot image of confidence map."""
        if self.poly is None:
            return

        fig, ax = plt.subplots(figsize=(8,8), dpi=120)
        xe = self.xmin + np.arange(self.n_cols + 1) * self.cell_size
        ye = self.ymin + np.arange(self.n_rows + 1) * self.cell_size
        
        conf = np.where(self.inside_cells, self.confidence, np.nan)
        mesh = ax.pcolormesh(xe, ye, conf, shading='flat')
        fig.colorbar(mesh, ax=ax, label='confidence')

        ax.plot(*np.vstack([self.poly, self.poly[:1]]).T, 'r-', lw=1.5)
        ax.set_aspect('equal')
        ax.set_xlabel('north (m)')
        ax.set_ylabel('east (m)')
        fig.savefig('./fig.png')
        plt.close(fig)

    def update_certainties(self, idx, detected: int, noise=None):
        return self.filter.step(z=detected, i=idx, R=noise)

    @property
    def confidence(self):
        """Get confidence of all cells in grid."""
        return 1 - self.filter.P
