"""MHR LOD0/1 independent head trial. Run the study through trial.py controls.

Expression indexing follows the original release's semantic table at
https://github.com/facebookresearch/MHR/blob/v1.2.2/docs/face-expressions.md .
"""

from functools import lru_cache
import numpy as np
from mhr_assets import source, convert
from mhr_fit import fit, smooth, fit_parameters, ORIGIN
from mhr_mesh import isolate, close
from mhr_tissue import blink_delta, balance_lids, seated, Spread, Chin, arcs
from mhr_oral import Insert
from mhr_lining import ocular, oral
from trial import target, dev, jaw, jaw_space, neutral


def remove_native_jaw(v, w, drop):
    """Estimate the native rigid component on the lower chin and unskin it.

    This preserves the sculpted flesh residual without layering the source
    jawDrop on top of the trial's authoritative hinge and glide.
    """
    chin = (w > 0.94) & (v[:, 2] < -86) & (v[:, 1] < 0) & (abs(v[:, 0]) < 35)
    p, q = v[chin], (v + drop)[chin]
    a, b = p.mean(0), q.mean(0)
    U, _, V = np.linalg.svd((p - a).T @ (q - b))
    R = (U @ V).T
    if np.linalg.det(R) < 0:
        raise ValueError("Invalid native jaw fit")
    return jaw_space(v + drop, w, (R, b - a @ R.T), inverse=True) - v


def facs(c):
    wt = np.zeros(72)
    for i, side in enumerate(("smileL", "smileR")):
        smile = c[side]
        wt[4 + i] = 0.32 * smile
        wt[32 + i] = 0.90 * smile
        wt[58 + i] = 0.18 * smile
        wt[34 + 2 * i] = 0.24 * c["oo"]
        wt[35 + 2 * i] = 0.23 * c["oo"]
        wt[40 + i] = 0.55 * c["oo"]
        wt[38 + i] = 0.09 * c["seal"]
        wt[44 + 2 * i] = 0.48 * c["ff"]
        wt[54 + i] = 0.16 * c["aa"]
        wt[70 + i] = 0.11 * smile + 0.47 * c["aa"] + 0.24 * c["tongue"] + 0.58 * c["ff"]
        wt[12 + i] = c["blink"]
        wt[14 + i] = 0.34 * c["down"] * (1 - c["blink"])
    wt[24] = 0.57 * c["jaw"]
    return wt


class Head:
    def __init__(self, actor, lod):
        self.actor, self.lod = dev(actor), lod
        self.landmarks = target(actor)["landmarks"]
        self.pivot = 0.5 * (self.landmarks["left_tmj"] + self.landmarks["right_tmj"])
        ids, t, w, uv, native, neck, lip, eye_rings = isolate(lod)
        self.n = len(ids)
        self.rim = lip
        self.lid_rings = eye_rings
        self.ids = ids
        p, self.eyes = fit(actor, lod, ids)
        p = balance_lids(p, t, eye_rings, self.eyes)
        self.wet = p[np.searchsorted(ids, [2743, 2744])].mean(0)
        p, self.hi, self.lo, self.lip_pairs = seated(p, t, lip, w, self.wet)
        self.base = p
        self.native_triangles = t
        self.skin_weights = w
        self.eye_masks = {}
        for key, centre in self.eyes.items():
            idx = np.where(np.linalg.norm(p - centre, axis=1) < 22)[0]
            self.eye_masks[key] = idx
        self.base = self.lid_clearance(p.copy())
        opts = close(self.base, t, w, uv, native, neck, lip, eye_rings, self.eyes, self.wet)
        (v, q, skin, chart, src), self.bindings = opts
        self.source_indices = np.r_[ids, np.full(len(v) - self.n, -1)]
        self.source_faces = src
        s = source(lod)
        orig = convert(s["base_shape"][ids]) - ORIGIN
        self.modes = convert(s["shape_vectors"][45:, ids])
        self.modes[24] = remove_native_jaw(orig, w, self.modes[24])
        self.lid_pairs = []
        for idx, key in enumerate(("EyeLeft", "EyeRight")):
            self.modes[12 + idx], pairs = blink_delta(
                self.base, t, eye_rings[key], self.eyes[key], self.modes[12 + idx]
            )
            self.lid_pairs.append(pairs)
        self.perioral = Spread(self.base, t, np.linalg.norm(self.base - self.wet, axis=1) < 55, 1.7)
        self.chin = Chin(self.base, t, self.landmarks["menton"])
        self.alpha = smooth((45.0 - np.linalg.norm(self.base - self.wet, axis=1)) / 12.0)[:, None]
        self.corners = []
        for i in lip[[np.argmin(self.base[lip, 0]), np.argmax(self.base[lip, 0])]]:
            r = np.linalg.norm(self.base - self.base[i], axis=1)
            ids = np.flatnonzero(r < 31.0)
            self.corners.append((i, ids, r[ids, None]))
        self.identity = fit_parameters(actor)[0]
        # Round the lower vermilion as it rolls out during parted speech.
        # The wet edge and labiodental stop must keep their own trajectories.
        x = abs(self.base[:, 0] - self.wet[0])
        bulge = (
            smooth((21.0 - x) / 10.0)
            * smooth(self.lo / 1.6)
            * smooth((8.0 - self.lo) / 5.0)
            * smooth((self.hi - self.lo) / 2.0)
        )
        self.roll = bulge[:, None] * [0, -1.15, 0.42]
        # Complete closure pins only the wet margin. The surrounding folds
        # retain the native pressor's response.
        mask = smooth(np.minimum(self.hi, self.lo) / 6.0)
        self.modes[38:40] *= mask[None, :, None]
        self.modes[12:16] *= smooth((np.minimum(self.hi, self.lo) - 25.0) / 18.0)[None, :, None]
        self.insert = Insert(
            self.wet, np.linalg.norm(self.landmarks["left_chelion"] - self.landmarks["right_chelion"])
        )
        self.rest = dict(Body=(v, q), **self.insert.rest)
        self.jaw_weights = dict(Body=skin, **self.insert.jaw_weights)
        self.uv = dict(Body=chart, **self.insert.uv)

        # Calibrate the labiodental stop on the actual fitted central
        # incisors, keeping the crowns rigid under the shared TMJ trajectory.
        self.ff_delta = np.zeros_like(self.base)
        self.ff_delta, self.ff_sites = self.pressure()

    def pressure(self):
        c = neutral(jaw=0.13, ff=1)
        p = self.pose(c)["Body"][: self.n]
        enamel = self.rest["UpperTeeth"][0]
        normal = np.array([0.0, 1.0, 0.5])
        tooth = enamel[(enamel @ normal).argmin()]
        _, lower = arcs(self.rim, self.base)
        x = abs(p[lower, 0] - self.wet[0])
        roll = np.zeros_like(self.base)
        roll[lower, 1:] = (tooth[1:] - p[lower, 1:]) * smooth((17.0 - x) / 12.0)[:, None]
        # Gentle overdrive, projected onto the occlusal support half-space.
        # Only the yielding lip is affected. Pressure depth is capped at .6 mm.
        witness = lower[x <= 5.0]
        roll[witness] += np.array([0.0, 0.26, 0.13])
        overshoot = ((p[witness] + roll[witness] - tooth) @ normal) / (normal @ normal)
        if overshoot.max() * np.linalg.norm(normal) > 0.60:
            raise ValueError("Labiodental pressure budget exceeded")
        roll[witness] -= (overshoot + 0.0004)[:, None] * normal
        field = Spread(self.base, self.native_triangles, self.alpha[:, 0] > 0, 6.0, self.rim)
        delta = field.apply(roll)
        delta[self.rim] = roll[self.rim]
        return delta, witness

    def lid_clearance(self, p):
        for key, centre in self.eyes.items():
            ix = self.eye_masks[key]
            local = p[ix] - centre
            r = np.linalg.norm(local, axis=1)
            # Keep a finite wall between the globe-sliding return and the
            # outer lid, including when a downward gaze crowds the rim.
            p[ix] += local * (np.maximum(0, 13.28 - r) / r)[:, None]
        return p

    def contact(self, c):
        rows = []
        if c["jaw"] == 0 and not (c["aa"] or c["oo"] or c["ff"] or c["tongue"]):
            rows.append(self.lip_pairs)
        # Engage contact for the final fraction of a millimetre of travel.
        if c["blink"] >= 0.98:
            rows.extend(self.lid_pairs)
        mass = np.ones(len(self.rest["Body"][0]))
        if c["ff"] >= 0.999999:
            mass[self.ff_sites] = 0.0
        return np.vstack(rows) if rows else np.empty((0, 4)), mass

    def pose(self, c):
        transform = jaw(c, self.pivot)
        weights = facs(c)
        idx = np.flatnonzero(weights)
        d = np.einsum("kij,k->ij", self.modes[idx], weights[idx])
        # Retain exact closure through the ocular and seal contributions.
        f = smooth(np.minimum(self.hi, self.lo) / 5.0)[:, None]
        sealed = c["seal"] + c["blink"] + c["down"] * (1 - c["blink"])
        # Blend corrective motion into the attached skin of the vestibules.
        v = self.rest["Body"][0].copy()
        v[: self.n] += d
        p = jaw_space(v, self.jaw_weights["Body"], transform)
        motion = p[: self.n] - self.base
        p[: self.n] += self.alpha * (self.perioral.apply(motion) - motion) * (1 - sealed * (1 - f))
        # A small neighbourhood of each commissure moves together. Without
        # this support the newly parted rim stretches against its own tip.
        motion = p[: self.n] - self.base
        for centre, ids, r in self.corners:
            relative = motion[ids] - motion[centre]
            weight = 0.93 * (1.0 - r / 31.0) ** 2
            p[ids] -= relative * weight
        p[: self.n] += c["ff"] * self.ff_delta
        roll = smooth(3 * c["jaw"] + c["smileL"] + c["smileR"]) * (1.0 - c["ff"])
        p[: self.n] += roll * self.roll
        self.chin.apply(p[: self.n], c["jaw"])
        p = self.lid_clearance(p)
        for name, (offset, edge, angles) in zip((*self.lid_rings, "lip"), self.bindings):
            if name == "lip":
                rows, _ = oral(p[edge], angles, self.wet, transform, c["ff"], self.base[edge], c["oo"])
            else:
                rows = ocular(p[edge], angles, self.eyes[name])
            x = rows.reshape(-1, 3)
            p[offset : offset + len(x)] = x
            p[offset + len(x)] = rows[-1].mean(0)
        return dict(Body=p, **self.insert.pose(c, transform))


@lru_cache(maxsize=4)
def build(actor, lod=0):
    return Head(actor, lod)
