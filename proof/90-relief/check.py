"""Sanity checks of differential signs, boundary conditions and oblique scoring."""

import numpy as np
from observe import screened
from score import perturb
from base import unit

# The exact Neumann eigenfunction of the first difference operator.
x, y = np.meshgrid(np.arange(60), np.arange(43))
z = np.cos(np.pi * (x + 0.5) / 60)
g = -2 * np.tan(np.pi / 120) * np.sin(np.pi * (x + 0.5) / 60)
a = screened(g, g * 0, np.ones(z.shape, bool), 12, 1.0)
lam = 2 - 2 * np.cos(np.pi / 60)
np.testing.assert_allclose(a, z * (lam / (lam + 1 / 144)), atol=2e-5)
flat = np.broadcast_to([0.0, 0.0, 1.0], (*x.shape, 3))
# Positive height along camera x and image y turns a normal left and up.
shift = perturb(flat, 0.20 * (x * 0.4 + y * 0.3), np.ones(x.shape))
np.testing.assert_allclose(
    shift, np.broadcast_to(unit(np.array([-0.4, 0.3, 1.0])), flat.shape), atol=1.0e-6
)
print("Screened solution and gradient signs passed")
