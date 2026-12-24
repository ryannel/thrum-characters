"""Neutral pose dummy, dimensionless coordinates in body heights. No texture or scan fields.
X to image right in front, Y down, Z towards the front camera. Positive yaw faces image left.
"""
import numpy as np
from PIL import Image, ImageFilter

VIEWS = {"front": (0, 0), "left45": (45, 0), "left": (90, 0), "left135": (135, 0),
         "rear": (180, 0), "right135": (-135, 0), "right": (-90, 0), "right45": (-45, 0),
         "high": (45, 35), "low": (-135, -35)}


def axes(yaw, pitch):
    a, b = np.deg2rad([yaw, pitch])
    c, d, s, t = np.cos(a), np.cos(b), np.sin(a), np.sin(b)
    return np.array([[c, 0, -s], [s*t, d, c*t], [s*d, -t, c*d]])


def guide(view, output):
    # Analytic orthographic ellipsoids. A monochrome finish avoids new colour labels.
    rot = axes(*VIEWS[view])
    w, h = 1024, 1536
    scale = h * .91
    z = np.full((h, w), -np.inf)
    grey = np.full((h, w), 246.)
    def part(mid, radii, direction=(0, 1, 0)):
        v = np.array(direction, dtype=float)
        v /= np.linalg.norm(v)
        x = np.cross(v, [0, 0, 1])
        x /= np.linalg.norm(x)
        mat = rot @ np.stack([x, v, np.cross(x, v)]).T @ np.diag(radii)
        a = np.linalg.inv(mat @ mat.T)
        cx, cy, cz = rot @ (np.array(mid) - [0, .5, 0])
        u, v = w/2 + scale*cx, h/2 + scale*cy
        r = scale*max(radii)+1
        # np.mgrid does not clip the grid to image bounds like z[box] does.
        box = np.s_[max(int(v-r), 0):min(int(v+r+1), h),
                    max(int(u-r), 0):min(int(u+r+1), w)]
        yy, xx = np.mgrid[box]
        x, y = (xx-u)/scale, (yy-v)/scale
        q = a[2, 0]*x + a[2, 1]*y
        disc = q*q - a[2, 2]*(a[0, 0]*x*x + 2*a[0, 1]*x*y + a[1, 1]*y*y - 1)
        dz = (np.sqrt(np.maximum(0, disc)) - q) / a[2, 2]
        keep = (disc >= 0) & (cz + dz > z[box])
        z[box][keep] = (cz + dz)[keep]
        n = a @ np.stack([x[keep], y[keep], dz[keep]])
        n /= np.maximum(1e-8, np.linalg.norm(n, axis=0))
        grey[box][keep] = 126 + 65 * (np.array([-.28, -.57, .77]) @ n)
    def limb(p, q, radius, depth):
        p, q = np.array(p), np.array(q)
        d = q-p
        part((p+q)/2, [radius, np.linalg.norm(d)*.5+radius*.53, depth], d)
    part([0, .062, 0], [.047, .062, .056])
    part([0, .089, .027], [.039, .043, .035])
    part([0, .081, .062], [.008, .015, .013])
    part([0, .144, 0], [.035, .063, .036])
    part([0, .202, 0], [.118, .049, .056])
    part([0, .266, .011], [.107, .102, .084])
    part([0, .364, 0], [.083, .108, .061])
    part([0, .475, -.006], [.122, .093, .084])
    for s in [-1, 1]:
        part([s*.048, .078, 0], [.007, .019, .011])
        arm = [s*.106, .203, 0], [s*.162, .363, -.005], [s*.221, .493, .009]
        limb(*arm[:2], .035, .036)
        limb(*arm[1:], .028, .027)
        limb(arm[2], [s*.238, .548, .011], .023, .013)
        for i in range(4):
            x = .238 + (1.5-i)*.011
            limb([s*x, .54, .011], [s*(x+.006 + (1.5-i)*.004), [.584,.593,.59,.58][i], .015], .0046, .005)
        limb([s*.252, .517, .012], [s*.279, .542, .021], .007, .007)
        leg = [s*.058, .494, -.006], [s*.064, .733, .014], [s*.062, .945, -.009]
        limb(*leg[:2], .061, .07)
        limb(*leg[1:], .042, .044)
        part([s*.062, .964, -.01], [.024, .034, .032])
        part([s*.062, .982, .026], [.029, .018, .075])
    img = Image.fromarray(grey.astype('uint8'))
    box = Image.fromarray(np.isfinite(z)).getbbox()
    x, y, r, b = box
    ratio = min(.91*h/(b-y), .92*w/(r-x))
    out = img.transform((w, h), Image.Transform.AFFINE,
                        (1/ratio, 0, (x+r-w/ratio)/2, 0, 1/ratio, (y+b-h/ratio)/2),
                        Image.Resampling.BICUBIC, fillcolor=246)
    out.filter(ImageFilter.GaussianBlur(2)).convert("RGB").save(output)
