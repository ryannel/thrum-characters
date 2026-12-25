"""A common, untuned transfer rig. No native weights, corrective nets or control rig."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .inputs import SIDES, FINGERS, Source

UP = np.array([0., 1., 0.])
FWD = np.array([0., 0., 1.])
LEFT = np.array([1., 0., 0.])


def norm(v):
    return np.linalg.norm(v, axis=-1)


def unit(v):
    return v / np.maximum(norm(v)[..., None], 1e-12)


def smooth(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0., 1.)
    return t * t * (3 - 2 * t)


def graph(source):
    lengths = np.array([len(p) for p in source.polygons])
    origins = np.cumsum(lengths) - lengths
    i = np.concatenate(source.polygons)
    j = np.roll(i, -1)
    j[origins + lengths - 1] = i[origins]
    if not np.all(np.bincount(i, minlength=len(source.v)) >= 3):
        raise ValueError("Body contains isolated vertices")
    lengths = norm(source.v[j] - source.v[i])
    mesh = csr_matrix((lengths, (i, j)), shape=(len(source.v),) * 2)
    if mesh.nnz != len(i) or (mesh - mesh.T).nnz != 0:
        raise ValueError("Body boundary, non-manifold edge or inconsistent winding")
    if len(source.v) - len(i) // 2 + len(source.polygons) != 2:
        raise ValueError("Body must be a closed genus-zero surface")
    return mesh


@dataclass
class Skeleton:
    source: Source
    j: dict
    tails: dict
    parents: dict
    weights: np.ndarray
    names: tuple

    def index(self, bone):
        return self.names.index(bone)

    @property
    def h(self):
        return self.source.h

    def length(self, name):
        return norm(self.tails[name] - self.j[name])


def layout(src):
    h = src.h
    markers = dict(src.landmarks)
    # Symmetric bind pivots suppress a spurious stride bias while retaining
    # every asymmetric point of the actual rest cage.
    flip = np.array([-1., 1., 1.])
    for key in list(markers):
        if key.startswith("Left"):
            other = "Right" + key[4:]
            markers[key] = (markers[key] + flip * markers[other]) / 2
            markers[other] = markers[key] * flip
        elif not key.startswith("Right"):
            markers[key] = markers[key] * [0, 1, 1]
    hip = np.array([0., *markers["LeftUpLeg"][1:]])
    markers["Hips"] = hip
    # Use the same three spinal pivot fractions on each subject.
    for name, f in zip(("Spine", "Spine1", "Spine2"), (.16, .37, .64)):
        markers[name] = (1 - f) * hip + f * markers["Neck"] - h * .012 * FWD
    j, tails, parents = {}, {}, {}

    def add(key, parent, target, pivot=None):
        j[key] = markers[key] if pivot is None else pivot
        tails[key] = markers[target] if isinstance(target, str) else target
        parents[key] = parent
        if norm(j[key] - tails[key]) < .001:
            raise ValueError(f"Tiny bone {key}")

    chain = ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head")
    for p, k, q in zip((None, *chain), chain, (*chain[1:], markers["Head"] + .09 * h * UP)):
        add(k, p, q)
    for side, sign in SIDES.items():
        def s(name):
            return side + name
        # The collar rotates about a common sternoclavicular station.
        markers[s("Shoulder")] = np.array([sign * h * .013,
                                            markers[s("Arm")][1] - .005 * h,
                                            markers[s("Arm")][2] + .045 * h])
        add(s("Shoulder"), "Spine2", s("Arm"))
        add(s("Arm"), s("Shoulder"), s("ForeArm"))
        add(s("ForeArm"), s("Arm"), s("Hand"))
        add(s("Hand"), s("ForeArm"), s("HandMiddle1"))
        for digit in FINGERS:
            prefix = s("Hand") + digit
            for number in range(1, 4):
                add(prefix + str(number), prefix + str(number - 1) if number > 1 else s("Hand"),
                    prefix + str(number + 1))
        add(s("UpLeg"), "Hips", s("Leg"))
        add(s("Leg"), s("UpLeg"), s("Foot"))
        add(s("Foot"), s("Leg"), s("ToeBase"))
        add(s("ToeBase"), s("Foot"), markers[s("ToeBase")] + .042 * h * FWD)
        for link in ("Arm", "ForeArm", "UpLeg", "Leg"):
            name = s(link)
            start, vector = j[name], tails[name] - j[name]
            add(name + "Bend", name, start + .15 * vector, start)
            for i, t in enumerate((.34, .68) if link == "ForeArm" else (.5,)):
                suffix = str(i + 1) if link == "ForeArm" else ""
                add(name + "Twist" + suffix, name, start + (t + .25) * vector, start + t * vector)
    return j, tails, parents


def hand_weights(source, mesh, j, side, weights, hand):
    h = source.h
    ids = np.flatnonzero(hand > 0)
    v = source.v[ids]
    tree = cKDTree(v)
    label = side + "Hand"
    # Geodesics partition the fingers without crossing the air between digits.
    tips = [j[label + digit + "3"] * .3 + source.landmarks[label + digit + "4"] * .7 for digit in FINGERS]
    dist = dijkstra(mesh[ids][:, ids], indices=tree.query(tips)[1])
    assigned = np.argmin(dist, axis=0)
    remain = np.ones(len(ids))
    for k, digit in enumerate(FINGERS):
        prefix = label + digit
        a, b, c = [j[prefix + str(t)] for t in (1, 2, 3)]
        d = source.landmarks[prefix + "4"]
        mask = assigned == k
        blend = smooth(-h * .013, h * .016, (v - a) @ unit(b - a)) * mask
        joint2 = smooth(-h * .008, h * .008, (v - b) @ unit(c - a)) * blend
        joint3 = smooth(-h * .006, h * .006, (v - c) @ unit(d - b)) * joint2
        for number, influence in enumerate((blend - joint2, joint2 - joint3, joint3), 1):
            weights[prefix + str(number)][ids] = hand[ids] * influence
        remain -= blend
    weights[label][ids] = hand[ids] * remain


def skin(source, j):
    mesh = graph(source)
    v, h = source.v, source.h
    weights = {k: np.zeros(len(v)) for k in j}
    torso = np.ones(len(v))
    for side, sign in SIDES.items():
        def key(name):
            return side + name

        def p(name):
            return j[key(name)]

        x = sign * v[:, 0]
        # An elbow section and distances along surface edges identify the
        # upper arm even in the close Studio A-pose. No torso/arm ray leaks.
        elbow = p("ForeArm")
        shoulder = p("Arm")
        axis = unit(elbow - shoulder)
        arm_t = (v - shoulder) @ axis
        length = norm(elbow - shoulder)
        seeds = np.flatnonzero((abs(arm_t - length * .7) < h * .009)
                               & (norm(v - shoulder - arm_t[:, None] * axis) < h * .052)
                               & (x > shoulder[0] * sign * .95))
        if not len(seeds):
            raise ValueError("No shoulder seeds")
        along = .7 * length - dijkstra(mesh, indices=seeds, min_only=True)
        fore_dir = unit(p("Hand") - elbow)
        fore_t = (v - elbow) @ fore_dir
        wrist_ring = np.flatnonzero((abs(fore_t - h * .09) < h * .012)
                                    & (norm(v - elbow - fore_t[:, None] * fore_dir) < h * .043))
        wrist_d = dijkstra(mesh, indices=wrist_ring, min_only=True)
        # A second (distal) distance field prevents falloff towards the hand.
        # Blend the turn through a plateau wider than the deltoid.
        s = np.maximum(along, .7 * length + .11 * h - wrist_d)
        s = np.where(wrist_d < .7 * length - along, h, s)
        proximal = x - sign * shoulder[0] + .22 * (v[:, 1] - shoulder[1])
        s -= np.maximum(0., s - proximal) * smooth(.022 * h, -.019 * h, x - sign * shoulder[0])
        s = np.where(x < 0, -.2 * h, s)
        arm = smooth(-.052 * h, .064 * h, s)
        cap = smooth(-.012 * h, .113 * h, s)
        clav = smooth(.017 * h, .11 * h, x) * smooth(-.127 * h, -.012 * h, v[:, 1] - shoulder[1])
        clav *= smooth(.065 * h, .002 * h, v[:, 1] - shoulder[1])
        es = (v - elbow) @ unit(unit(p("Hand") - elbow) + axis)
        elbow_in = smooth(-.054 * h, .012 * h, es)
        fore = smooth(-.012 * h, .05 * h, es)
        wrist_axis = unit(p("Hand") - elbow)
        length = norm(p("Hand") - elbow)
        wrist_s = (v - p("Hand")) @ wrist_axis
        wrist = smooth(-.027 * h, .020 * h, wrist_s)

        weights[key("Shoulder")] = clav * (1 - arm)
        weights[key("ArmBend")] = arm * (1 - cap)
        upper = arm * cap * (1 - elbow_in)
        w = smooth(-.14 * h, -.032 * h, es)
        weights[key("Arm")] = upper * (1 - w)
        weights[key("ArmTwist")] = upper * w
        weights[key("ForeArmBend")] = arm * cap * elbow_in * (1 - fore)
        lower = arm * cap * elbow_in * fore
        field = lower * (1 - wrist)
        phase = np.clip((1 + wrist_s / length) * 2.85 - .26, 0, 2)
        for i, bone in enumerate(("ForeArm", "ForeArmTwist1", "ForeArmTwist2")):
            weights[key(bone)] = field * np.maximum(1 - abs(phase - i), 0)
        hand_weights(source, mesh, j, side, weights, lower * wrist)
        torso -= arm + weights[key("Shoulder")]

    other = np.maximum(0., torso)
    # Symmetric pelvic crossfade. A smooth central partition avoids a seam at
    # the gluteal cleft. Leg shafts, ankle and toes retain separate supports.
    for side, sign in SIDES.items():
        def key(name):
            return side + name

        def p(name):
            return j[key(name)]

        split = smooth(-.030 * h, .030 * h, sign * v[:, 0])
        distance = p("UpLeg")[1] - v[:, 1]
        leg = other * split * smooth(-.072 * h, .045 * h, distance)
        thigh = smooth(-.015 * h, .114 * h, distance)
        ks = p("Leg")[1] - v[:, 1]
        knee = smooth(-.069 * h, .013 * h, ks)
        shin = smooth(-.013 * h, .069 * h, ks)
        ankle = smooth(-.043 * h, .015 * h, p("Foot")[1] - v[:, 1])
        toe = smooth(-.023 * h, .018 * h, (v - p("ToeBase")) @ unit(p("ToeBase") - p("Foot")))
        weights[key("UpLegBend")] = leg * (1 - thigh)
        a = leg * thigh * (1 - knee)
        tw = smooth(.05 * h, .18 * h, distance)
        weights[key("UpLeg")] = a * (1 - tw)
        weights[key("UpLegTwist")] = a * tw
        weights[key("LegBend")] = leg * thigh * knee * (1 - shin)
        b = leg * thigh * knee * shin
        tw = smooth(.06 * h, .20 * h, ks)
        weights[key("Leg")] = b * (1 - ankle) * (1 - tw)
        weights[key("LegTwist")] = b * (1 - ankle) * tw
        weights[key("Foot")] = b * ankle * (1 - toe)
        weights[key("ToeBase")] = b * ankle * toe
        torso -= leg

    column = np.maximum(torso, 0)
    active = "Hips"
    for next_name, r in zip(("Spine", "Spine1", "Spine2", "Neck", "Head"), (.061, .07, .08, .036, .038)):
        distance = v[:, 1] - j[next_name][1]
        if next_name == "Neck":
            distance -= .6 * np.maximum(0., np.abs(v[:, 0]) - .045 * h)
        if next_name == "Head":
            distance += .65 * np.maximum(0., v[:, 2] - j[next_name][2])
            distance += .013 * h
        share = smooth(-r * h, r * h, distance)
        weights[active] = column * (1 - share)
        column *= share
        active = next_name
    weights["Head"] = column

    a = np.column_stack(list(weights.values()))
    if np.min(a) < -1e-8 or np.min(a.sum(1)) < .999:
        raise ValueError("Invalid skin partition")
    # Screened Laplacian in physical metres. A fixed number of averaging
    # steps would unfairly smooth the sparse cages more than MHR.
    length = np.asarray(mesh.sum(1)).ravel() / np.diff(mesh.indptr)
    i, jj = mesh.nonzero()
    local = (.5 * (length[i] + length[jj]) / mesh.data).clip(.3, 3.)
    kernel = csr_matrix((local, (i, jj)), shape=mesh.shape)
    lap = diags(np.asarray(kernel.sum(1)).ravel()) - kernel
    radii = [(.002 if "Hand" in n and not n.endswith("Hand") else
              .006 if n.endswith("Hand") or "Foot" in n or "ToeBase" in n else
              .009 if "ForeArm" in n or n in ("Head", "Neck") else
              .023 if "Arm" in n or "Shoulder" in n or n == "Spine2" else .019) for n in j]
    pin = (length / (h * (a @ radii))) ** 2
    a = splu((lap + diags(pin)).tocsc()).solve(a * pin[:, None])
    # Keep the independent head trial and the planted soles mechanically
    # isolated. The mouth is never a blend between the neck and the skull.
    head = smooth(.835, .878, v[:, 1] / h + .21 * np.maximum(0., v[:, 2] / h))
    head *= smooth(.067, .029, np.abs(v[:, 0]) / h)
    a *= 1 - head[:, None]
    a[:, list(j).index("Head")] += head
    sole = smooth(.043, .020, v[:, 1] / h)
    a *= 1 - sole[:, None]
    for side, sign in SIDES.items():
        s = sole * (sign * v[:, 0] > 0)
        toe = smooth(-.023 * h, .018 * h,
                     (v - j[side + "ToeBase"]) @ unit(j[side + "ToeBase"] - j[side + "Foot"]))
        a[:, list(j).index(side + "Foot")] += s * (1 - toe)
        a[:, list(j).index(side + "ToeBase")] += s * toe
    # Four influences without a discontinuous drop at the winner boundary.
    fifth = np.partition(a, -5, axis=1)[:, -5]
    a = np.maximum(0., a - fifth[:, None])
    a[a < 1e-6] = 0.
    a /= a.sum(1)[:, None]
    if not np.isfinite(a).all() or not (np.count_nonzero(a, axis=1) <= 4).all():
        raise ValueError("Four-weight reduction failed")
    return a


def bind(source):
    j, tails, parents = layout(source)
    return Skeleton(source, j, tails, parents, skin(source, j), tuple(j))
