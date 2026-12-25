"""Independently orient the lower crowns after seating a paired arch.

All angles apply once, in the bind pose. The mandible driver remains the sole
source of movement. Distances are in millimetres. Each crown keeps its formed
shape and gingiva follows the same weighted transforms it used at transfer.
"""

from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from .crown_chain import Spacing
from .separation import project


@dataclass(frozen=True)
class Bearing:
    # Amount of the upper row's local angular change inherited in the lower.
    central: float = 1.0
    lateral: float = 1.0
    # Rotation toward the midline, radians about the arch's anterior axis.
    tip: float = 0.0
    flank: float = 0.0
    # Choice of pivot, ease of depth correction, exact or minimum support.
    forward: float = 0.0
    depth: float = 1.0
    exact: bool = False

    def __post_init__(self):
        if not (
            0 <= self.central <= 1
            and 0 <= self.lateral <= 1
            and abs(self.tip) <= 0.12
            and abs(self.flank) <= 0.12
            and abs(self.forward) <= 3
            and 0.1 <= self.depth <= 4
            and isinstance(self.exact, bool)
        ):
            raise ValueError("Check independent row controls")


class Opponent:
    def __init__(self, layout, positions, driver, parameters):
        if (
            not np.array_equal(layout.slots, driver.layout.slots)
            or positions.shape != (len(layout.binding), 3)
            or not np.isfinite(positions).all()
            or driver.names[6] != "incisors"
        ):
            raise ValueError("Check transferred assembly")
        self.layout = layout
        self.driver = driver
        self.x = parameters.copy()
        self.frame = Rotation.from_rotvec(0.09 * self.x[3:6]).as_matrix()
        self.anchor = driver.matrices(self.x)[:, :3].transpose(0, 2, 1)
        # Identify the installed translations, including the final seating.
        self.centres = np.stack([m.mean(0) for m in layout.pieces])
        actual = np.stack([positions[layout.owners == i].mean(0) for i in layout.slots])
        self.origin = (
            actual - layout.origin - np.einsum("kij,kj->ki", self.anchor, self.centres)
        )
        self.support = Spacing(layout)
        if (
            np.max(abs(self.bind(self.anchor, self.origin) - positions)) > 5.0e-5
            or np.max(abs(self.support.apply(self.anchor, self.origin) - self.origin))
            > 5.0e-5
        ):
            raise ValueError("Wrong baseline for independent row fit")

    def bind(self, A, h):
        m = np.concatenate([A.transpose(0, 2, 1), h[:, None]], axis=1)
        return self.layout.binding @ m.reshape(-1, 3) + self.layout.origin

    def orientation(self, control):
        A = self.anchor.copy()
        slots = self.layout.slots
        for address, scale in enumerate((control.central, control.lateral), 1):
            # Undo the driver's bounded angular response to scale the actual
            # angle. The corresponding orientation also respects the flare.
            x = self.x.copy()
            if scale == 1:
                continue
            x[6] = np.arctanh(scale * np.tanh(self.x[6] * 0.42)) / 0.42
            use = abs(slots) == address
            A[use] = self.driver.matrices(x)[use, :3].transpose(0, 2, 1)
        angle = np.sign(slots) * np.select(
            [abs(slots) == 1, abs(slots) == 2], [control.tip, control.flank]
        )
        A = Rotation.from_rotvec(angle[:, None] * self.frame[:, 2]).as_matrix() @ A

        def metric(m):
            return m.transpose(0, 2, 1) @ m

        if not np.allclose(metric(A), metric(self.anchor), rtol=0.0, atol=1.0e-9):
            raise ValueError("Shape changed during reorientation")
        return A

    def solve(self, control):
        A = self.orientation(control)
        C = self.centres + [0, 0, control.forward]
        preferred = self.origin + np.einsum("kij,kj->ki", self.anchor - A, C)
        fix = self.support
        a, b = fix.left, fix.right
        inv = np.linalg.inv(A)
        n = np.einsum("ni,nij->nj", fix.n, inv[a] + inv[b])
        n /= np.linalg.norm(n, axis=1)[:, None]
        # Spacing supplies a feasible set of offsets. Use only its pairwise
        # normal components. Let *both* neighbours share each correction.
        E = np.eye(len(A))[b] - np.eye(len(A))[a]
        M = (E[:, :, None] * n[:, None]).reshape(len(n), -1)
        error = M @ (fix.apply(A, preferred) - preferred).ravel()
        weight = np.ones_like(preferred)
        weight[:, 2] = control.depth
        weight[abs(self.layout.slots) > 3] *= 0.12
        T = M * weight.ravel()
        if control.exact:
            shift = np.linalg.lstsq(T, error, rcond=None)[0]
        else:
            shift = project(np.zeros(M.shape[1]), np.eye(M.shape[1]), T, error)
        h = preferred + shift.reshape(-1, 3) * weight
        gap = fix.gap + T @ shift - error
        if not np.isfinite(gap).all() or np.any(gap < fix.gap - 3.0e-6):
            raise ValueError("Lost separation")
        return self.bind(A, h), gap
