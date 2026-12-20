"""Separate fixed illumination from pigment on the common HM08 facial island.

The centre, the angular projection and the Studio retexture can have very
different exposures. Only transfer a *relative* shift supported by both
auxiliary maps. Work below pore scale in frequency, at the same physical
support on each LOD. No portrait is projected in the viewer.
"""
from functools import lru_cache

import cv2
import numpy as np

from base import T, obj, ramp
from raster import read, raster, interp

# At 1024 there are about three samples per mm on the central island.
SIZE = 1024


@lru_cache(maxsize=1)
def _chart():
    """Soft support in template space, independent of individual proportions.

    Build once from the same subdivision and UV transform as the exported
    head. Position here labels anatomical regions, never a target shape.
    """
    from anatomy import head_topology
    from conform import LID, mirror
    from mesh import Mesh
    from nasal import cavity, outer, RIM
    from pinna_material import INTERIOR
    v = obj(T / 'base.obj')[0]
    ids, q, uv, t = head_topology()
    eye = v[LID].mean(0)
    centre = eye * [0., 1., 1.]
    def both(seed):
        return np.isin(ids, np.r_[seed, mirror()[seed]]).astype(float)
    masks = np.c_[cavity(len(v))[ids], both(outer + RIM), both(INTERIOR), both(LID)]
    island = Mesh('Face', (v[ids]-centre)*100., q, uv, t, 'Skin', masks).subd()
    vi, ui, tri = island.split()
    xy = island.uv[ui]*[SIZE, -SIZE]+[-.5, SIZE-.5]
    hit, bar, _ = raster(np.c_[xy, np.ones(len(xy))], tri, SIZE)
    valid = hit >= 0
    values = np.c_[island.v, island.w][vi].astype('f')
    maps = np.zeros((SIZE, SIZE, 7), 'f')
    maps[valid] = interp(values, tri, hit[valid], bar[valid])
    x, y, z, depth, rim, ear, lid = cv2.split(maps)
    ax = abs(x)
    central = ramp(72., 55., ax)*ramp(-60., -23., z)
    cheek = ramp(26., 39., ax)*ramp(-61., -37., y)*ramp(-5., -15., y)
    forehead = ramp(20., 39., y)*ramp(88., 61., y)
    bridge = ramp(22., 14., ax)*ramp(-45., -28., y)*ramp(19., 8., y)
    aperture = (depth > .024) | (rim > .24)
    ocular = (lid > .05) | (((ax-eye[0]*100.)/15.)**2+(y/6.)**2 < 1.)
    def distance(mask):
        return cv2.distanceTransform((~mask).astype('B'), cv2.DIST_L2, 5)
    safe = ramp(1., 9., distance(aperture))*ramp(3., 16., distance(ocular))
    valid = valid.astype('f')
    support = central*ramp(-56., -39., y)*ramp(97., 70., y)*safe*valid
    meter = support*np.maximum(cheek, forehead)
    pinna = (1.-ramp(1., 15., distance(ear > .54)))*valid
    # Keep a generous exclusion around moving coloured tissue. Include
    # the under-eye trough, corners of the nose and the skin around the
    # mouth. A light fixed in the plate can affect *both* cheeks.
    wet = (v[474,1]-eye[1])*100.
    # Follow the outer roll rather than discarding an ellipse around the
    # entire mouth. The corners and underside can carry strong cast light.
    from articulation import ROWS
    top, bottom = [(v[rings[-1]]-centre)*100. for rings in ROWS]
    high = np.interp(ax, top[:,0], top[:,1])
    low = np.interp(ax, bottom[:,0], bottom[:,1])
    tissue = (ax<=max(top[-1,0],bottom[-1,0])) & (y<=high) & (y>=low)
    brow = ((ax-abs(eye[0])*100.)/24.)**2 + ((y-16.)/7.)**2 < 1.
    clear = ramp(1., 9., distance(aperture | ocular | tissue | brow))
    exposed = valid*central*clear*ramp(wet-44., wet-22., y)*ramp(96., 70., y)
    return (support, meter, bridge*support, pinna, depth, rim, ear), exposed, distance(tissue)


def regions():
    return _chart()[0]


def exposed_skin():
    return _chart()[1]


def lip_distance():
    return _chart()[2]


def ear_support(confidence, interior=None):
    """Release rear fill only on the camera-visible inner pinna.

    The posterior skin field covers surfaces looking toward the back.
    A fold in the front of the ear can have exactly that orientation.
    Require independent angular coverage and distance from the cut.
    Keep the neck seam, back of the ear and genuinely unseen regions.
    """
    h, w = confidence.shape[:2]
    if interior is None:
        interior = cv2.resize(regions()[-1], (w, h))
    inner = ramp(.16, .75, interior)
    free, side = confidence[:, :, 0], confidence[:, :, 1]
    return inner*ramp(.68, .99, free)*ramp(.16, .68, side)


def smooth(a, sigma):
    # Gaussian scale expressed at SIZE, not the output texture resolution.
    return cv2.GaussianBlur(a, (0, 0), sigma)


def average(a, w, sigma):
    mass = smooth(w, sigma)
    return smooth(a*w, sigma) / np.maximum(mass, 1.e-5), mass


def level(rgb):
    """Luminance in approximate stops. Keep all channel detail at full size."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[1] != rgb.shape[0]:
        raise ValueError('Expected a square RGB facial atlas')
    data = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype('f') / 255.
    light = ((np.maximum(data, .04) + .055) / 1.055)**2.4
    return np.log2(light @ np.float32([.2126, .7152, .0722]))


def registered(sides, native):
    """Does the angular ear match this position better than a displaced one?

    Compare the same folds without using absolute skin brightness. Use a
    quarter of the ear width as a substantial displacement. Require positive
    agreement in the best tenth of the displaced controls, per ear.
    """
    inside = regions()[-1]
    a, b = [smooth(t, 2.) - smooth(t, 10.) for t in (sides, native)]
    answer = []
    for side in (-1, 1):
        y, x = np.where((inside > .5) & (side*(np.arange(SIZE)-SIZE/2.) > 0.))
        def standard(values):
            r = values - values.mean()
            return r / max(float(np.linalg.norm(r)), 1.e-6)
        reference = standard(a[y,x])
        def score(dx, dy):
            return float(reference @ standard(b[y+dy,x+dx]))
        value = score(0, 0)
        radius = np.ptp(x)/4.
        controls = [score(round(radius*np.cos(t)), round(radius*np.sin(t)))
                    for t in np.arange(16)*np.pi/8.]
        answer.append(dict(agreement=round(value, 4), displaced=round(float(np.quantile(controls, .90)), 4),
                           accept=bool(value > max(.0, np.quantile(controls, .90)))))
    return answer


def ear_mask(field, matches):
    if not matches:
        return np.zeros_like(field)
    mask = field.copy()
    for match, part in zip(matches, np.hsplit(mask, 2)):
        if not match['accept']:
            part.fill(0.)
    return mask


def registration(folder):
    side = folder/'projection.jpg'
    native = folder/'retexture.jpg'
    if not (side.is_file() and native.is_file()):
        return None
    return registered(level(read(side)), level(read(native)))


def agreement(direct, side, native):
    """Signed allowance up to the nearest corroborating observation."""
    a, b = side - direct, native - direct
    return np.sign(a)*np.minimum(abs(a), abs(b))*(a*b > 0.)


def band_gain(corrected, support, bridge, ear):
    """Match only broad extraneous illumination. Protect high-contrast marks.

    In a profile the other camera's aperture may hit skin on this side.
    An auxiliary atlas that disagrees with the other one should not paint
    any of its local features. Nor should a dark mole or a beard decide
    how bright to make its neighbours. Reject those votes before filtering.
    """
    shared = support.copy()
    for x in corrected:
        shared *= ramp(-2., -.86, x) * ramp(1.55, .89, x)
    blurred = [average(x, shared, 7.) for x in corrected]
    (front, mass), (side, _), (native, _) = blurred
    delta = agreement(front, side, native)
    # Estimate only the excess asymmetry. This cannot create a directional
    # gradient on a balanced face, or reverse one. Split the repair towards
    # the side for which both views support a greater exposure change.
    diff, ds, dn = [x - x[:, ::-1] for x in (front, side, native)]
    excess = np.maximum(0., abs(diff) - np.maximum(abs(ds), abs(dn)))
    direction = ramp(.06, .33, excess)
    extent = np.minimum(support, support[:, ::-1])*ramp(.06, .45, np.minimum(mass, mass[:, ::-1]))
    evidence = np.maximum(0., -np.sign(diff)*delta)
    split = (evidence+.024)/(evidence+evidence[:, ::-1]+.048)
    amount = np.minimum(excess, .97)*direction*extent
    gain = -np.sign(diff)*amount*split
    # An underlit nasal sidewall can be present in all three views.
    # Limit the common part of the cast when independent estimates of
    # absolute exposure at this location both favour the same change.
    extra = agreement(gain, side-front, native-front)
    same = np.sign(extra) == -np.sign(diff)
    change = np.clip(extra, -.21, .29)*bridge*extent*same*ramp(.13, .52, abs(diff))*.58
    limit = (abs(diff)-amount).clip(0)
    gain += np.clip(change, -limit*.5, limit*.5)
    # The ear has its own exposure. Compare slopes relative to the rim
    # on the same side. A dark canal supported by all three observations
    # remains dark. The geometry and runtime AO still shade the bowl.
    left = np.arange(len(ear)) < len(ear)//2
    for half in (left, ~left):
        keep = (ear > .6) & half
        if not keep.any():
            continue
        local = [x - np.median(x[keep]) for x in corrected]
        a, b, c = [average(x, ear, 2.)[0] for x in local]
        err = agreement(a, b, c)
        lift = np.clip(err, -.28, .9)*ramp(.12, .48, abs(err))
        gain += ear*half*lift*.81
    return smooth(gain, 2.)


def orientation(points, uv, faces):
    """Neutral geometric normals on the same UV grid as the light meters."""
    from base import normals
    hit, bar, _ = raster(np.c_[uv*SIZE-.5, np.ones(len(uv))], faces, SIZE)
    keep = hit >= 0
    field = np.zeros((SIZE, SIZE, 3), 'f')
    field[keep] = interp(normals(points, faces).astype('f'), faces, hit[keep], bar[keep])
    return field


def directional_component(front, field, w):
    """Estimate the part of the low-frequency signal explained by normals.

    Compare local deviations to remove broad pigment trends. Fit to
    interleaved tiles twice, rejecting weak, unstable or unsupported
    directions. A single patch or one dark freckle cannot set the key.
    """
    def band(x):
        return average(x, w, 5.)[0]-average(x, w, 31.)[0]
    light = band(front)
    n = np.stack([band(f) for f in cv2.split(field)], axis=-1)
    select = (w>.56)&(smooth(w, 9.)>.47)
    y,x = np.where(select)
    if len(x)<400:
        return np.zeros_like(w)
    tile = (x//32+y//32)%2
    out = []
    for parity in (0,1):
        use = tile==parity
        if use.sum()<200:
            return np.zeros_like(w)
        a = n[y[use],x[use]].astype(float)
        b = light[y[use],x[use]].astype(float)
        mass = np.ones(len(a))
        for _ in range(3):
            aw = a.T*mass
            c = np.linalg.solve(aw@a + np.eye(3)*len(a)*.001, aw@b)
            err = abs(a@c-b)
            mass = np.minimum(1., max(.04, 1.5*np.median(err))/np.maximum(err, 1.e-6))
        out.append(n @ c.astype('f'))
    return agreement(np.zeros_like(w), *out)


def shared_contrast(corrected, support, trust, field=None):
    """Reduce only extra low frequency contrast confirmed by both sources.

    Unlike a left-right difference this catches bilateral shadows. Work
    in stops about each map's own skin exposure. The more conservative
    of the two other maps sets the limit. No pigment is copied across
    cameras. A source with a stronger shadow, a visible beard or no data
    can veto a change. Leave protected features and isolated marks out
    of the estimate and fade smoothly back to the original at the edges.
    """
    w = support*trust
    for x in corrected:
        w = w*ramp(-1.85, -.97, x)*ramp(1.48, .85, x)
    (front, mass), (side, _), (native, _) = [average(x, w, 9.) for x in corrected]
    deeper = np.maximum(0., abs(front)-np.maximum(abs(side), abs(native)))
    reliability = ramp(.13, .57, mass)*ramp(.60, .18, abs(side-native))
    allow = ramp(.06, .26, deeper)*reliability
    amount = -np.sign(front)*np.minimum(.62, deeper)*allow
    if field is not None:
        # Two captures can both carry the same shadow. In that case
        # require a second, independent vote from the geometry itself.
        # Bound the repair by the less shaded observation AND the
        # predicted change. Never inject a synthetic grade into flat skin.
        predicted = directional_component(corrected[0], field, w)
        alt = np.maximum(0., abs(front)-np.minimum(abs(side), abs(native)))
        limit = np.minimum(np.maximum(0., np.sign(front)*predicted), alt)
        hint = np.minimum(.51, limit)*ramp(.06,.26,alt)*ramp(.13,.57,mass)
        amount = -np.sign(front)*np.maximum(abs(amount),hint)
    return smooth(amount, 2.)*support*trust


def confidence(folder):
    """Use only the joint visible support recorded in both UV projections."""
    weight = np.ones((SIZE, SIZE), 'f')
    for name in ('confidence.png', 'retexture-confidence.png'):
        if not (folder/name).is_file():
            return None
        data = cv2.resize(read(folder/name), (SIZE,SIZE), interpolation=cv2.INTER_AREA)
        weight = np.minimum(weight, data[:,:,1].astype('f')/255.)
    return ramp(.08, .47, smooth(weight, 4.))


def residual(base, sides, native, matches, trust=None, field=None):
    support, meter, bridge, ear, *_ = regions()
    src = [level(x) for x in (base, sides, native)]
    keep = meter > .5
    corrected = [x - np.median(x[keep]) for x in src]
    # Missing or painted UV data has no reliable exposure. An empty
    # region must not be interpreted as a very dark face.
    if any((x[keep] < -7.5).mean() > .1 for x in src):
        return np.zeros_like(support)
    gain = band_gain(corrected, support, bridge, ear_mask(ear, matches))
    if trust is not None:
        corrected[0] += gain
        gain += shared_contrast(corrected, exposed_skin(), trust, field)
    return gain


def cast_tint(images, gain, trust):
    """Some plates contain a cool highlight opposite a warm shadow.

    Recover broad colour ratios relative to each camera's own meter.
    A coloured mark by itself is insufficient. Require an exposure
    change AND the same relative bias in both other observations.
    """
    if trust is None or not np.any(abs(gain) > .03):
        return None
    meter = regions()[1] > .5
    mask = exposed_skin()*trust
    angles = []
    for image in images:
        rgb = cv2.resize(image,(SIZE,SIZE),interpolation=cv2.INTER_AREA).astype('f')
        log = 2.4*np.log2(np.maximum(14.,rgb+14.025))
        delta = log[:,:,[0,2]]-log[:,:,1:2]
        angles.append(delta-np.median(delta[meter],axis=0))
        ev = level(image)
        mask *= ramp(-1.65,-.87,ev-np.median(ev[meter]))
    x = []
    for channel in (0,1):
        votes = [average(a[:,:,channel],mask,9.)[0] for a in angles]
        x.append(np.clip(agreement(*votes),-.25,.25))
    weight = ramp(.13,.5,smooth(mask,9.))*ramp(.03,.16,smooth(abs(gain),7.))
    return np.stack((x[0],np.zeros_like(mask),x[1]),axis=2)*(weight*mask)[:,:,None]


def apply_gain(albedo, gain, tint=None):
    """Apply broad exposure, preserving pores and small marks."""
    if not np.any(gain):
        return
    n = len(albedo)
    full = cv2.resize(gain, (n, n), interpolation=cv2.INTER_LINEAR)
    active = np.abs(full) > 1.e-4
    if tint is not None:
        amount = cv2.resize(tint, (n, n), interpolation=cv2.INTER_LINEAR)
        active |= np.max(abs(amount),axis=2) > 1.e-4
        amount = amount[active]
    rgb = albedo[active].astype('f')
    shift = full[active, None]
    if tint is not None:
        # Preserve the measured luminance when correcting colour.
        luma = (np.maximum(rgb,0.)+14.025)**2.4 * np.float32([.2126,.7152,.0722])
        ratio = (luma*np.exp2(amount)).sum(1)/luma.sum(1)
        shift = shift + amount - np.log2(ratio)[:,None]
    value = (rgb + .055*255.) * np.exp2(shift/2.4) - .055*255.
    if albedo.dtype == np.uint8:
        value = value.round()
    albedo[active] = np.clip(value, 0., 255.)


def rim_return(albedo, normals):
    """Suppress a second projected aperture *outside* the fitted passage.

    A source hole can cross the anatomical rim. The shader then lights
    the displaced photographic edge in addition to the modelled opening.
    Look for a dark trough next to a brighter return and a coincident
    tangent deflection. Never let a sample of the cavity set the skin tone.
    """
    _, _, _, _, d, r, _ = regions()
    n = len(albedo)
    # Work locally at final texture pitch. The last ring is only a few
    # texels across on a distance map. Derive those maps from this master.
    rows, cols = np.where(r > .1)
    scale = n / SIZE
    def bounds(p):
        return slice(int(p.min())-15, int(p.max())+16)
    y, x = bounds(rows), bounds(cols)
    box = np.s_[round(y.start*scale):round(y.stop*scale),
                round(x.start*scale):round(x.stop*scale)]
    skin, normal = albedo[box], normals[box]
    h, w = skin.shape[:2]
    depth, rim = [cv2.resize(a[y, x], (w, h)) for a in (d, r)]
    near = cv2.distanceTransform((rim < .50).astype('B'), cv2.DIST_L2, 5)/scale
    exterior = ramp(.13, .015, depth)
    zone = ramp(7., 2., near)*exterior
    lum = skin.astype('f') @ np.float32([.2126, .7152, .0722])
    ref, mass = average(lum, exterior, 4.5*scale)
    edge, hit = average(lum, exterior*ramp(.3, .7, rim), 4.5*scale)
    outer, _ = average(lum, exterior, .74*scale)
    # A legitimate fold on the outside of the ala has no intervening
    # bright rim. Reject a single pore or a dark return without that gap.
    high = np.minimum(ref, edge)
    dark = (high - outer)/np.maximum(8., high)
    occupied = ramp(.025, .14, dark)*ramp(.02, .10, hit)*ramp(.15, .55, mass)
    risk = smooth(zone*occupied, scale)*exterior
    halo = cv2.dilate(risk, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2*round(2.6*scale)+1,)*2))
    # Reconnect the skin to the rim with a monotone falloff. Otherwise
    # a bright return adjoining a residual dark arc reads as two rims.
    # Limit changes to affected neighbourhoods and keep pore-scale relief.
    near_opening = ramp(.32, .12, depth)*ramp(8., 2., near)
    protect = near_opening*ramp(.04, .62, smooth(halo, 1.1*scale))
    texture = smooth(lum, .36*scale)
    target = ref*(1.-.10*ramp(.05, .34, depth))
    delta = protect*np.clip(target-texture, -.19*ref, .37*ref)
    skin += delta[:, :, None]
    slope = normal[:, :, :2]
    slope -= protect[:, :, None]*smooth(slope, .56*scale)*.94
    ok = protect > 0
    normal[ok] /= np.maximum(1.e-6, np.linalg.norm(normal[ok], axis=1, keepdims=True))
    return dict(correctedTexels=int((protect > .15).sum()), peakLift=round(float(delta.max()), 2))


def balance(albedo, sides, native, normals, matches, trust=None, field=None):
    gain = residual(albedo, sides, native, matches, trust, field)
    apply_gain(albedo, gain, cast_tint((albedo,sides,native), gain, trust))
    return dict(rim=rim_return(albedo, normals), ears=matches,
                minEV=round(float(gain.min()), 4), maxEV=round(float(gain.max()), 4),
                areaOverTenth=round(float((abs(gain) > .1).mean()), 6))


def apply(folder, albedo, normals, matches, chart=None):
    side = folder/'projection.jpg'
    native = folder/'retexture.jpg'
    if not (side.is_file() and native.is_file()):
        return
    field = orientation(*chart) if chart is not None else None
    return balance(albedo, read(side), read(native), normals, matches, confidence(folder), field)
