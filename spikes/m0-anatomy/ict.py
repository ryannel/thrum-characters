"""M0-B. USC ICT-FaceKit Light adapter. All geometry is in Blender axes, mm."""

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from ict_fit import fit
from ict_oral import articulation, laplacian, seat, split, tongue_pose
from ict_source import load
from trial import dev, jaw, jaw_space, neutral, pitch, target


def ease(x):
    a = np.clip(x, 0., 1.)
    return a*a*(3-2*a)


def lip_ribbons(q):
    """Follow opposite quad edges to get two rows of corresponding lip sites."""
    seeds = [(5525, 6334), (5524, 6317), (5523, 6302), (5522, 6285),
             (5527, 6263), (5526, 6284), (5533, 6301), (5532, 6315),
             (5531, 6316), (5534, 6333), (5513, 6319), (5529, 6335),
             (5530, 6336), (5535, 6051), (6633, 6693), (11279, 12477), (11270, 12572)]
    neighbors = {}
    for row in q[:13226].tolist():
        if not any(5500 < i < 6550 or 6632 <= i <= 6705 or i >= 11248 for i in row):
            continue
        for i, j in zip(row, row[1:] + row[:1]):
            neighbors.setdefault(i, {}).setdefault(j, set()).update(row)
            neighbors.setdefault(j, {}).setdefault(i, set()).update(row)
    rows = []
    for a, b in seeds:
        ring = [a, b]
        for _ in range(72):
            prev, v = ring[-2:]
            onward, = neighbors[v].keys() - neighbors[v][prev]
            ring.append(onward)
        if ring[0] not in neighbors[ring[-1]]:
            raise ValueError("Broken ICT lip loop")
        rows.append(ring)
    rows = np.asarray(rows)
    return rows[:, np.arange(-18, 19)], rows[:, np.arange(55, 18, -1)]


def natural_jaw(native, facs, lap):
    """Extract native tissue residuals by undoing the measured lower-arch pose."""
    teeth = slice(19247, 21451)
    p = native[:14062]
    d = facs["jawOpen"]
    a, b = native[teeth], (native + d)[teeth]
    a0, b0 = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a-a0).T @ (b-b0))
    r = vt.T @ u.T
    angle = np.arctan2(r[2, 1], r[1, 1])
    r = pitch(angle)
    t = b0 - a0 @ r.T
    full = p @ r.T + t - p
    w = (d[:len(p)] * full).sum(1) / (full*full).sum(1).clip(min=1e-8)
    w = sparse.linalg.spsolve(sparse.eye(len(p), format="csc") + .3*lap.tocsc(), w.clip(0., 1.))
    w = np.where(w < .007, 0., w.clip(0., 1.))
    local = jaw_space(p + d[:len(p)], w, (r, t), inverse=True) - p
    return w, local * (np.radians(15.) / angle)


def rest_lips(x, top, bottom, opened):
    """Separate the folded commissures and seat the wet border at rest."""
    a, b = x[top], x[bottom]
    mid = gaussian_filter1d((a[7] + b[7]) * .5, 1, axis=0)
    offset = np.abs(np.arange(-18, 19))
    corner = ease((offset-10)/7)
    for s, row in ((1, top), (-1, bottom)):
        p = x[row]
        z = np.interp(p[:, :, 0], mid[:, 0], mid[:, 2])
        gap = .09 + .45*corner
        delta = np.maximum(0, gap - s * (p[:, :, 2] - z))
        p[:, :, 2] += s * gaussian_filter1d(delta, .6, axis=0)
        x[row] = p
    # Redistribute the unmodified model's nearly coincident corner loops
    # along their own opening direction. Keep the central roll and Cupid's bow.
    ring = np.arange(len(top))[:, None]
    collar = ease((ring+1)/4) * ease((17-ring)/4)
    amt = .055 * ease((offset-12)/5.) * collar
    lift = amt[:, :, None] * (opened[top] - opened[bottom])
    x[top] += lift
    x[bottom] -= lift
    rim = np.column_stack([top, bottom[:, ::-1]])
    smooth = gaussian_filter1d(x[rim], .7, axis=1, mode="wrap")
    mask = ease((offset-8)/5.) * ease((ring+2)/4.) * ease((17-ring)/4.)
    x[rim] += (smooth-x[rim]) * np.column_stack([mask, mask[:, ::-1]])[:, :, None]


def seal_pose(rest, top, bottom, f):
    """Wet-to-wet apposition. Each terminal lower site rests on an upper edge."""
    x = rest.copy()
    ring = np.arange(len(top))[:, None]
    influence = ease((ring+1)/7.) * ease((13-ring)/6.)
    mid = .5 * (x[top[7]] + x[bottom[7]]) + [0., -.25, .12]
    mid = gaussian_filter1d(mid, .72, axis=0)
    for sign, row in ((1, top), (-1, bottom)):
        pts = x[row]
        move = mid - pts[7] + [0., 0., sign*1e-5]
        for i, j, side in ((0, 1, -1), (-1, -2, 1)):
            endpoint = mid[j] + [.60*side, -.15, .20]
            contact = endpoint if sign > 0 else .5*(endpoint + mid[j])
            move[i] = contact - pts[7, i] + [0., 0., sign*1e-5]
        pts += influence[:, :, None] * move
        z = np.interp(pts[:, :, 0], mid[:, 0], mid[:, 2])
        gap = .13 * np.minimum(abs(ring-7), 3.)
        pts[:, :, 2] += sign * influence * np.maximum(0., gap-sign*(pts[:, :, 2]-z))
        x[row] = pts
    for i, j in ((0, 1), (-1, -2)):
        x[bottom[7, i]] = .5 * (x[top[7, i]] + x[top[7, j]]) - [0., 0., 2e-5]
    # Carry the smile dimples and chin pad through the press, without forcing
    # the native mouthClose (a jaw counter-rotation) over an already shut jaw.
    free = np.ones(len(rest))
    free[np.r_[top.ravel(), bottom.ravel()]] = 0.
    return x - rest + .07 * (f["mouthPress_L"]+f["mouthPress_R"]) * free[:, None]


def vowel_roll(model, skin, c):
    """Round the posed vermilion before resolving contact against the teeth.

    Fair closed loops across both modiolus folds. The vertical target of the
    pucker comes from this actor's posed centre on each loop, so the aperture
    follows the native tissue and jaw. The pressure and seal endpoints have
    zero activation. No changes to the neutral, quad starts or wet constraints.
    """
    aa, oo = c["aa"], c["oo"]
    active = aa + oo
    if active <= 0.:
        return
    top, bottom = model.upper, model.lower
    ring = np.arange(len(top))[:, None]
    j = np.abs(np.arange(-18, 19))
    folded = ease((j-10.)/6.)
    outer = ease((ring+2.)/5.)
    collar = outer * ease((13.-ring)/6.)
    lining = outer * ease((17.-ring)/6.)
    rim = np.column_stack([top, bottom[:, ::-1]])
    weight = active * collar * (.48+.52*folded)
    fair = gaussian_filter1d(skin[rim], 2.75, axis=1, mode="wrap")
    skin[rim] += np.column_stack([weight, weight[:, ::-1]])[:, :, None] * (fair-skin[rim])
    center_z = .5 * (skin[top[7, 18], 2] + skin[bottom[7, 18], 2])
    roll = ease((ring+1.)/4.) * ease((10.-ring)/5.) * (1.-ease((j-7.)/9.))
    side = ease((j-2.)/7.) * ease((18.-j)/6.)
    for sign, row in ((1, top), (-1, bottom)):
        q = skin[row]
        q[:, :, 1] -= active * roll * (.10 if sign > 0 else .72)
        q[:, :, 1] -= (aa*.05+oo*.58) * collar * folded
        arc = center_z + np.cos(j*np.pi/37.) * (q[:, 18:19, 2]-center_z)
        # Stop the lateral squeeze before the deep lining folds over itself.
        q[:, :, 0] *= 1.-.13 * oo * collar * ease((j-1.)/14.)
        q[:, :, 2] += .53 * oo * lining * (arc-q[:, :, 2])
        q[:, :, 2] += sign * .85 * oo * collar * side
        if sign < 0:
            flank = ease((j-10.)/5.) * ease((19.-j)/3.)
            q[:, :, 1] -= (oo*1.50+aa*.40) * flank * outer * ease((10.-ring)/6.)
            recess = (.12+.55*ease((j-1.)/8.)) * ease((18.-j)/6.)
            q[:, :, 2] -= oo * lining * ease((ring-5.)/5.) * recess
        # Taper across successive loops at the corners without flattening
        # the paired pads at the centre or touching the Cupid's bow.
        blend = .89 * active * collar * folded
        q += blend[:, :, None] * (gaussian_filter1d(q, 1.35, axis=0)-q)
        skin[row] = q


def lip_support(model):
    """Crown-facing sites. The cavity roof, commissures and wet edges stay free."""
    i = model.lining_ids
    _, y, z = model.native[i].T
    interior = np.zeros(14062)
    interior[i] = ease((-y-88)/10.) * ease((-z-12)/10.) * ease((z+49)/7.)
    lower = ease((-model.native[:14062, 2]-29.)/10.)
    ring = np.arange(17)[:, None]
    flank = ease((18.-abs(np.arange(-18, 19)))/5.)
    for moving, rows in ((False, model.upper), (True, model.lower)):
        alpha = interior * (lower if moving else 1.-lower)
        alpha[rows] = ease((ring-7)/(1. if moving else 2.)) * flank
        idx = np.flatnonzero(alpha > 0)
        yield moving, idx, alpha[idx]


def cavity(model):
    """Seat the native backing wall around the full dental roots.

    The outer head includes an inner lining, separate from the gingiva and
    floor. Give it space around both arches in the same frame used to fit the
    teeth. Blend through a broad collar so the lining can follow lip motion
    anteriorly and travel with the corresponding arch farther inside.
    """
    src = model.native[model.lining_ids]
    _, y, z = src.T
    w = ease((-z-24.)/15.)
    blend = 1.-(1.-ease((abs(z+32.)-6.)/10.))*(1.-ease((y+97.)/18.))
    p = src.copy()
    p[:, 0] *= 1.12 + .08*ease((z+34.)/14.)*ease((y+85.)/24.)
    p[:, 1] -= 1.5*ease((-y-64.)/30.)
    p[:, 2] += (2.+2.5*ease((y+75.)/26.))*ease((z+22.)/12.)
    p[:, 2] -= 1.15*w + 6.*ease((-z-42.)/11.)
    q = p @ model.oral_rotation.T * model.scale + model.oral_origin
    return q, w, blend


def pressure(model, skin, transform, ff):
    """Frictionless anterior lip support measured in each arch's own space.

    The parabolas approximate the outer enamel contours of the pinned Light
    crowns. Only a narrow strip of lining can respond. The FF crest rolls
    under two actual incisal points, with 25 microns of numerical clearance
    before the actor scale. No translations or deformation of dental tissue.
    """
    r, t = transform
    rot, s, origin = model.oral_rotation, model.scale, model.oral_origin
    if ff > 0:
        rows = model.lower
        x, y, z = ((skin[rows[7]]-origin) @ rot / s).T
        edge = model.native[[18150, 18074]]
        delta = edge[:, 0] - x[[17, 19]]
        dx = np.interp(np.arange(37), [13, 17, 18, 19, 23], [0, delta[0], -x[18], delta[1], 0])
        d = np.maximum((x+dx)**2 - edge[0, 0]**2, 0.)
        goal = np.column_stack([dx, edge[0, 1] + .019*d-y, edge[0, 2]-.025-.005*d-z])
        w = ease((13.-abs(x))/8.) * (ff**2)
        ring = np.arange(len(rows))
        profile = ease((ring+2)/8.) * ease((13-ring)/5.)
        skin[rows] += profile[:, None, None] * w[:, None] * (goal @ rot.T * s)
    for moving, idx, alpha in model.support:
        p = skin[idx]
        if moving:
            p = (p-t) @ r
        x, y, z = ((p-origin) @ rot / s).T
        bound = (-106.35+.032*x*x) if moving else (-108.71+.026*x*x)
        gap = y-bound
        shift = .5 * (gap+np.sqrt(.25+gap**2)) * alpha * ease((26-abs(x))/6.)
        shift *= ease((-z-30.)/2.) if moving else ease((z+37.)/4.)
        axis = rot[:, 1] @ r.T if moving else rot[:, 1]
        skin[idx] -= shift[:, None] * axis * s


def ocular(p, eyes):
    """Smooth radial exclusion keeps both lids outside the single-shell globes."""
    for target_point in eyes.values():
        r = p - target_point
        dist = np.linalg.norm(r, axis=1)
        sel = dist < 19
        d = dist[sel, None]
        gap = 12.35 - d
        pad = .5 * (gap + np.sqrt(gap*gap + 1.2)) * ease((19-d)/4)
        p[sel] += r[sel] * (pad/d)


def fit_blink(base, native, f, lap):
    """Seat wet margins together on both lids without closing the tear duct."""
    # Three source rims, tracked around the left eye. The caruncle occupies
    # columns 18:25. The opposite side is the same tracked material in mirror.
    rims = np.array([
        [3761, 3795, 3794, 4132, 3793, 3792, 3791, 3790, 3789, 4161, 3753,
         3788, 4131, 3787, 3786, 3785, 3784, 3783, 3782, 3781, 3780, 4432,
         3779, 3778, 3777, 3776, 3775, 3774, 3773, 3772, 3771, 3770, 3769,
         3768, 3767, 3766, 3765, 3764, 3763, 3762, 3831, 4433],
        [3721, 3760, 3759, 4133, 3758, 3757, 3756, 3755, 3754, 4162, 4190,
         3752, 4130, 3751, 3750, 3749, 3748, 3747, 3796, 3797, 3798, 4431,
         3799, 3800, 3737, 3736, 3735, 3734, 3733, 3732, 3731, 3730, 3729,
         3728, 3727, 3726, 3725, 3724, 3723, 3722, 3832, 4434],
        [2811, 2810, 3200, 4134, 2856, 2846, 3243, 2932, 2850, 4163, 2924,
         3265, 4129, 2858, 2857, 2859, 2899, 3746, 3587, 3588, 3589, 4430,
         3590, 3591, 2950, 3606, 3605, 2839, 2831, 2832, 2833, 2904, 2817,
         2820, 2823, 2822, 3101, 2828, 2830, 2812, 3833, 4435],
    ])
    dist, mirror = cKDTree(native[:6706]).query(native[rims]*[-1, 1, 1])
    assert dist.max() < .06 and len(np.unique(mirror)) == rims.size
    blink = f["eyeBlink_L"] + f["eyeBlink_R"]
    blink[:, 0] *= .4
    posed = base + blink
    force = np.zeros_like(base)
    weight = np.zeros(len(base))
    for r in (rims, mirror):
        i = np.arange(1, 18)
        a, b = r[:, i], r[:, -i]
        center = (posed[a[1]] + posed[b[1]]) * .5
        center[:, 2] = .70 * base[b[1], 2] + .30 * base[a[1], 2]
        center[:, 2] = gaussian_filter1d(center[:, 2], .9)
        for side, ids in ((1, a), (-1, b)):
            for ring, shift, lift in ((0, .24, .27), (1, 0., 1e-5), (2, -.44, .26)):
                ix = ids[ring]
                goal = center + [0., shift, side*lift]
                if ring != 1:
                    tangent = base[ix] - base[ids[1]]
                    tangent[:, 2] = side * np.maximum(.12, side*tangent[:, 2])
                    mix = np.clip((i - 12) / 4., 0, 1.)[:, None]
                    goal = goal*(1-mix) + (center + tangent)*mix
                force[ix] = goal - posed[ix]
                weight[ix] = 10000.
        # Continue the seam to the temporal canthus, preserving wall thickness.
        side = 1 if r is rims else -1
        edge = center[0] + [.45*side, .87, .27]
        radial = np.array([.92*side, -.41, 0.])
        for rr, off in enumerate((-.24, 0, .47)):
            k = r[rr, 0]
            force[k] = edge + radial*off - posed[k]
            weight[k] = 10000.
    # Screened harmonic extension uses the native shape's lids, brow and cheek
    # as a prior. Only the wet margins and the canthus are hard constraints.
    beta = .18
    final = sparse.linalg.spsolve(lap + sparse.diags(beta+weight),
                                  (force+blink)*weight[:, None] + beta*blink)
    final[weight > 1] = force[weight > 1] + blink[weight > 1]
    # Continue the seam to the medial corner. The last three pairs are tiny
    # and oblique. Rolling them linearly inwards keeps the inner and outer
    # surfaces ordered on either side of the wet edge. Leave 0.02 microns of
    # clearance for the native collision check before exact contact projection.
    closed = base + final
    for side, r in ((1, rims), (-1, mirror)):
        edge = .5 * (closed[r[1, 17]] + closed[r[1, -17]])
        closed[r[2, 17]] = edge + [-side*.40, -.43, .20]
        for i in range(18, 22):
            point = edge + (i-17) * np.array([-.23*side, .32, 0.])
            for sign in (1, -1):
                opposite = sign if i < 21 else 0
                closed[r[:, sign*i]] = point + [
                    [.081*side, .18, .13*opposite],
                    [0., 0., 1e-5*opposite],
                    [-.203*side, -.35, .208*opposite],
                ]
    return closed - base, rims, mirror


class ICT:
    def __init__(self, actor, data):
        self.actor = dev(actor)
        goal = target(actor)
        marks = goal["landmarks"]
        self.eyes = {"EyeLeft": marks["left_eye"], "EyeRight": marks["right_eye"]}
        self.pivot = .5 * (marks["left_tmj"] + marks["right_tmj"])
        self.native = data["neutral"]
        fitted, self.fit = fit(data, goal)
        self.base = split(self, data, fitted)
        self.weights = articulation(self)
        seat(self.native, self.base, self)
        f = dict(zip(data["names"], data["facs"], strict=True))
        lap = laplacian(data["polys"][:14034], 14062)
        self.weights[:14062], self.jaw_local = natural_jaw(self.native, f, lap)
        self.jaw_weights = {k: self.weights[i] for k, i in self.ids.items()}
        self.upper, self.lower = lip_ribbons(data["polys"])
        self.lining_ids = np.arange(11248, 13294)
        self.wall, self.wall_jaw, self.wall_blend = cavity(self)
        jw = self.jaw_weights["Body"]
        jw[self.lining_ids] += self.wall_blend * (self.wall_jaw-jw[self.lining_ids])
        self.support = list(lip_support(self))
        rest_lips(self.base, self.upper, self.lower, f["jawOpen"])
        self.f = {k: a[:14062] for k, a in f.items()}
        self.seal = seal_pose(self.base[:14062], self.upper, self.lower, self.f)
        self.blink, self.rim_l, self.rim_r = fit_blink(self.base[:14062], self.native, self.f, lap)
        edge = np.hstack([rim[1, 1:21] for rim in (self.rim_l, self.rim_r)])
        other = np.hstack([rim[1, :21:-1] for rim in (self.rim_l, self.rim_r)])
        self.lid_sites = edge, other
        self.lid_gap = np.linalg.norm(self.base[edge]-self.base[other], axis=1)
        self.rest = {k: (v, self.rest[k][1]) for k, v in self.pose(neutral()).items()}

    def lid_contact(self, c):
        # The short edges beside each canthus land before the broad centre.
        # Fade into apposition over 0.15 mm of predicted remaining excursion.
        return ease((.33-(1.-c["blink"])*self.lid_gap)/.15)

    def deform(self, c):
        f = self.f
        work = self.base.copy()
        skin = work[:14062]
        skin += self.jaw_local * c["jaw"]
        for side in "LR":
            smile = c["smile"+side]
            skin += smile * f["mouthSmile_"+side]
            skin += (.27 * smile) * f["cheekSquint_"+side]
            skin += (.18 * smile) * f["mouthDimple_"+side]
            skin += (.42*c["aa"] + .28*c["ff"] + .14*c["tongue"]) * f["mouthUpperUp_"+side]
            skin += (.20 * c["aa"]) * f["mouthLowerDown_"+side]
            skin += (.48 * c["down"] * (1.-c["blink"])) * f["eyeLookDown_"+side]
        skin += c["blink"] * self.blink
        skin += c["seal"] * self.seal
        skin += .13 * c["aa"] * f["mouthShrugUpper"]
        skin += c["oo"] * (.52*f["mouthFunnel"] + .88*f["mouthPucker"])
        skin += c["ff"] * (.43*f["mouthRollLower"] + .16*f["mouthShrugUpper"] +
                           .12*f["mouthShrugLower"])
        work[self.ids["Tongue"]] += tongue_pose(self, c)
        transform = jaw(c, self.pivot)
        work = jaw_space(work, self.weights, transform)
        vowel_roll(self, work[:14062], c)
        pressure(self, work[:14062], transform, c["ff"])
        lining = jaw_space(self.wall, self.wall_jaw, transform)
        work[self.lining_ids] += self.wall_blend[:, None] * (lining-work[self.lining_ids])
        # A trace of jaw motion persists into the seal. Let the wet surfaces
        # meet in the final 1% of the press, then compress the lip pads while
        # maintaining contact. The two terminal sites ride on opposite edges.
        if c["seal"] > .985:
            a, b = self.upper[7], self.lower[7]
            close = ease((c["seal"]-.985)/.005)
            gap = np.array([0., 0., 2.e-5])
            delta = .5*close*(work[a[1:-1]] - work[b[1:-1]] - gap)
            work[a[1:-1]] -= delta
            work[b[1:-1]] += delta
            for i, j in ((0, 1), (-1, -2)):
                mid = .5*(work[a[i]]+work[a[j]])
                work[b[i]] += close*(mid-work[b[i]]-gap)
        ocular(work[:14062], self.eyes)
        if c["blink"] > 0:
            a, b = self.lid_sites
            seat = self.lid_contact(c)[:, None] * (.5*(work[b]-work[a]) + [0., 0., 1e-5])
            work[a] += seat
            work[b] -= seat
        return work

    def pose(self, control):
        y = self.deform(control)
        return {k: y[i] for k, i in self.ids.items()}

    def contact(self, c):
        mass = np.ones(14062)
        pairs = []
        if c["ff"] >= 1.-1e-9:
            mass[self.lower[7, [17, 19]]] = 0.
        if c["blink"] > 0:
            a, b = self.lid_sites
            pairs += [(a[i], b[i], b[i], 1.) for i in np.flatnonzero(self.lid_contact(c) >= 1.)]
        # Engage before the two corner ribbons can pass through each other
        # in a linear blend between consecutive 60 Hz samples.
        if c["seal"] >= .98:
            low, up = self.lower[7], self.upper[7]
            pairs += [(i, j, j, 1.) for i, j in zip(low[1:-1], up[1:-1], strict=True)]
            pairs += [(low[i], up[i], up[j], .5) for i, j in ((0, 1), (-1, -2))]
        return np.asarray(pairs, float).reshape(-1, 4), mass


def build(actor):
    return ICT(dev(actor), load())
