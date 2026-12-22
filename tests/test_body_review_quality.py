"""Production decisions are stricter than the exploratory lock audit."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(ROOT/'proof/83-body'), str(ROOT/'pipeline'), *sys.path]):
    import h3_review_quality as quality
    import h3_review_detail as detail
    from depth.rays import View
    from depth.camera import Camera


def record(i, error=0.):
    def measure(tolerance):
        return dict(valid=4, covered=4, agreeing=4, worstObserved=error, tolerance=tolerance)
    name = str(i)
    score = dict(missed=0, outside=0, depth=measure(.02), angle=measure(25.))
    return dict(frames=[dict(name=str(j)) for j in range(3)], stats=dict(views={name:score}))


class TestBodyReviewQuality(unittest.TestCase):
    def test_native_window_pixel_centres_match_full_camera(self):
        cam = Camera(np.eye(3), 80., [37., 55., .1])
        frame = dict(camera=cam.record(), shape=[120, 80])
        sub = detail.crop_camera(frame, (800, 1200), (101, 173, 401, 573), (200, 150))
        p = np.array([[.03, .4, .01], [-.02, .15, .12]])
        x = cam.project(p)
        expected = ((x[:, :2]+.5)*10-[101, 173])*.5-.5
        np.testing.assert_allclose(sub.project(p)[:, :2], expected)
        np.testing.assert_allclose(sub.project(p)[:, 2], x[:, 2])
        with self.assertRaises(ValueError):
            detail.crop_camera(frame, (800, 1200), (101, 173, 401, 574), (200, 150))

    def test_angular_conflict_is_independent_of_mesh_and_misses(self):
        def vectors(angles):
            radians = np.radians(angles)
            return np.stack([np.sin(radians), np.zeros_like(radians), np.cos(radians)], axis=-1)
        whole = vectors([[0., 0., 0., 0.]])
        local = vectors([[0., 10., 11., 11.]])
        axes = vectors([0., 5., 8.])
        mask = np.ones((1, 4), bool)
        stats, image = detail.inspect(mask, whole, local, np.array([[0, 1, 2, -1]]), axes)
        self.assertEqual(stats,dict(valid=4,missing=1,whole=2,crop=3,both=2,conflict=2))
        self.assertEqual(image.tolist(), [[1, 1, 2, 2]])
        empty, again = detail.inspect(mask, whole, local, np.full((1,4), -1), axes)
        self.assertEqual(empty['missing'],4)
        self.assertEqual(empty['both'],0)
        np.testing.assert_array_equal(image, again)

    def test_gate_checks_export_before_accessing_a_future_camera(self):
        from types import SimpleNamespace
        rows = [record(0, .003), record(1)]
        def front():
            yield SimpleNamespace(name='0')
            self.fail("A failed front cannot request another photograph")

        with (patch.object(quality, 'inputs', side_effect=lambda *_: front()),
              patch.object(quality, 'read_mesh') as mesh,
              patch.object(quality.checks, 'measure', return_value=rows[0]['stats']['views']) as score):
            self.assertEqual(quality.gate(rows)['step'], 1)
            mesh.assert_called_once_with(quality.HOME, rows[0])
            score.return_value = record(0)['stats']['views']
            with self.assertRaisesRegex(ValueError, 'Reloaded'):
                quality.gate(rows)

    def test_old_errors_are_protected_including_window_counts(self):
        rows = [record(0), record(1)]
        review = dict(steps={k: {'0': 'map'} for k in 'ab'},
                      windows={k: {'0': 3} for k in 'ab'})
        quality.locked_maps(review, ['a', 'b'], rows)
        review['windows']['b']['0'] = 4
        with self.assertRaisesRegex(ValueError, 'errors changed'):
            quality.locked_maps(review, ['a', 'b'], rows)

    def test_gate_traverses_prefix_and_rejects_small_residuals(self):
        rows = [record(0), record(1)]
        self.assertEqual(quality.review_state(rows), dict(state='exact', steps=2))
        rows.append(record(2, 0.000001))
        check = quality.review_state(rows)
        self.assertEqual((check['step'], check['state']), (3, 'residual'))
        rows[1]['stats']['views']['1']['outside'] = 1
        self.assertEqual(quality.review_state(rows)['step'], 2)
        rows[0]['stats']['views']['0']['angle']['agreeing'] = 3
        self.assertEqual(quality.review_state(rows)['angle'], 1)
        with self.assertRaises(ValueError):
            quality.review_state([])

    def test_thresholds_are_inclusive(self):
        dz = np.array([-.021, -.02, -.005, -.001, 0, .0011, .0051], dtype='f')
        levels, counts = quality.bins(dz, quality.DEPTH)
        self.assertEqual(counts, [2, 4, 6])
        self.assertEqual(levels.tolist(), [3, 2, 1, 0, 0, 1, 2])

    def test_windows_include_missed_rays_and_exclude_invalid_rim(self):
        codes = np.array([[0, 1, 2, 3], [4, 5, 6+16, 7+4]], dtype=np.uint8)
        valid = np.array([[0, 0, 1, 0], [1, 1, 1, 1]], bool)
        box = [1, 0, 4, 2]
        self.assertEqual(quality.window_counts(codes, valid, box),
                         dict(box=box, valid=4, missed=1, depth=[0, 1, 2], normal=[2, 3, 3]))
        valid[0, 3] = True
        with self.assertRaises(ValueError):
            quality.window_counts(codes, valid, box)

    def test_numeric_fields_must_reproduce_saved_counts(self):
        cam = Camera(np.eye(3), 1., [0., 0., 0.])
        z = np.zeros((2, 4), dtype='f')
        valid = np.array([[0, 0, 1, 0], [1, 1, 1, 1]], bool)
        mask = valid.copy()
        mask[0, 3] = True
        axes = np.broadcast_to(np.array([0., 0., 1.]), z.shape+(3,))
        view = View('front', cam, z, valid, axes, foreground=mask)
        hit = np.array([[-1, 0, -1, 0], [0, 0, 0, 1]])
        rendered = np.array([[0, 0, 0, 0], [0, .003, -.009, .021]], dtype='f')
        triangles = np.array([[0., 0., 1.], [1., 0., 0.]])
        score = dict(missed=1, outside=1,
                     depth=dict(valid=5, covered=4, agreeing=3, tolerance=.02),
                     angle=dict(valid=5, covered=4, agreeing=3, tolerance=25))
        field, result = quality.classify(view, hit, rendered, triangles, score)
        self.assertEqual(field.tolist(), [[0, 1, 2, 3], [4, 5, 6+16, 7+12]])
        self.assertEqual(result, dict(valid=5, depth=[1, 2, 3], normal=[3, 3, 3]))
        score['depth']['agreeing'] = 4
        with self.assertRaisesRegex(ValueError, 'depth'):
            quality.classify(view, hit, rendered, triangles, score)
        score['outside'] = 0
        with self.assertRaisesRegex(ValueError, 'Outline'):
            quality.classify(view, hit, rendered, triangles, score)
