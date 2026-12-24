"""Cross section and finite-difference checks without private inputs."""

import numpy as np
from pathlib import Path
import unittest, sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.sagittal import (
    STATIONS,
    sections,
    distribution,
    project_profile,
    ProfileFit,
)
from harness.orbit import Camera, landmarks


def shape():
    # A long tapered side, with a much thicker disconnected accessory.
    v = np.array(
        [
            [x, y, z * (2 - y * 0.2)]
            for y in (0.0, 2.0)
            for z in (-0.08, 0.08)
            for x in (-0.1, 0.1)
        ]
    )
    faces = np.array([[0, 1, 5, 4], [2, 3, 7, 6], [1, 3, 7, 5], [2, 0, 4, 6]])
    return (
        np.vstack([v, v * [1, 1, 2]]),
        np.vstack([faces, faces + 8]),
        np.r_[np.ones(8), np.zeros(8)],
    )


class CastProfile(unittest.TestCase):
    def test_intersect_and_ignore_accessory(self):
        v, f, w = shape()
        bound = sections(v, f, w, 2)
        np.testing.assert_allclose(bound[:, 1], 0.08 * (2 - 0.4 * (1 - STATIONS)))
        np.testing.assert_allclose(bound[:, 0], -bound[:, 1])
        np.testing.assert_allclose(sections(v, f, w, 2, axis=0)[:, 1], 0.1)
        with self.assertRaises(ValueError):
            sections(v, f, w * 0, 2)

    def test_reflection_and_clipping(self):
        m = np.zeros((600, 300), bool)
        m[50:550, 75:175] = True
        a = project_profile(m, 1.8)
        b = project_profile(m[:, ::-1], 1.8, right=False)
        np.testing.assert_allclose(a, b)
        np.testing.assert_allclose(distribution(a), 0.36)
        m[0, 80] = True
        with self.assertRaises(ValueError):
            project_profile(m, 1.8)

    def test_first_order_shift(self):
        v, f, w = shape()
        s = SimpleNamespace(
            height=2.0,
            faces=f,
            skin=np.column_stack([w, 1 - w]),
            bones=["Spine", "RightArm"],
        )
        p = ProfileFit(s, sections(v, f, w, 2))
        shift = np.array([0, 0.0001, 0.004])
        batch = SimpleNamespace(vertices=lambda i: np.stack([v[i], v[i] + shift]))
        pred = p(batch, v)
        z, t, a, b = p.derivatives(v + shift)
        actual = z[1] - z[0] - p.target
        expected = (
            actual
            * p.gain
            / (0.014 * np.sqrt(1 + ((actual + 0.0001 * 0.032) / 0.051) ** 2))
        )
        np.testing.assert_allclose(pred[1], expected, atol=1.0e-7)

    def test_no_invented_pose_values(self):
        data = dict(
            mask=np.pad(np.ones((15, 9), bool), 5),
            pose=np.zeros((63, 3)),
            angle=(90.0, 0),
        )
        c = Camera("left", data, 1.76)
        self.assertEqual(landmarks(None, np.stack([c.init, c.init]), c).shape, (2, 0))
