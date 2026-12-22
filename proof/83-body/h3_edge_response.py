"""Paired colour controls for measuring camera-side errors on the stored front.

Use predictions from the same exposure with and without a single extra
colour mark. Corrections are evaluated only on those marks, never on a real
cover, a kept model, or a texture. All replays work offline.
"""
import argparse

import numpy as np
from PIL import Image
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.stats import spearmanr

from h3_cover_review import SOURCES, plan, verify_return
from h3_edge_light import DARK, MIN_SAMPLES, hint, scan
from h3_front_observe import angle, unit, HERE, RUN, read, encode, atomic, digest
from h3_metrics import subject_range
from h3_publish import INDEX, ROOT, checked
import h3_response_audit as other

PIN = HERE / "edge-response.json"
EARLIER = ("even48","fade48","inset48","compact48","blend48")


def band_values(field, gap, *, order=1):
    """Minimum first or second differences for a finite interior strip. All observed samples are fixed."""
    if field.shape[:2] != gap.shape or gap.dtype != bool or not gap.any() or order not in (1,2):
        raise ValueError("Check the field and the withheld band.")
    y,x = np.nonzero(gap)
    if min(y.min(),x.min(),len(gap)-1-y.max(),gap.shape[1]-1-x.max()) < order:
        raise ValueError("A free boundary requires an observed collar.")
    sl = tuple(slice(i.min()-order, i.max()+1+order) for i in (y,x))
    free = gap[sl].ravel()
    f = field[sl].astype(float).reshape(len(free),-1)
    f[free] = 0.
    h,w = gap[sl].shape
    def d(m):
        return sparse.diags([-1.,2.,-1.], [-1,0,1],shape=(m,m),format="csr")
    lap = sparse.kronsum(d(w),d(h),format="csc")
    system = lap if order==1 else lap@lap
    rows = system[free,:]
    if not np.isfinite(f[np.unique(rows.indices)]).all():
        raise ValueError("A measured neighbour is missing.")
    inferred = spsolve(rows[:,free],-(rows@f))
    if not np.isfinite(inferred).all():
        raise ValueError("A direction could not be estimated.")
    return inferred.reshape(field[gap].shape)


def median(a):
    if not len(a) or not np.isfinite(a).all():
        raise ValueError("No complete observations")
    return round(float(np.median(a)), 5)


def controls():
    """Verify every photo and the matching raw model outputs before reading them."""
    for name in SOURCES:
        _, record, _, folder = plan(name)
        if verify_return(record, folder) != SOURCES[name]:
            raise ValueError("Different maps")
        if not read(HERE / "cover-evidence.json")[name]["control"]["clear"]:
            raise ValueError("The test mark overlaps a cover")
        yield name, folder, folder.parent / "image.png"
    files = read(INDEX)["files"]
    for name in EARLIER:
        checked(name, files[name])
        yield name, ROOT / name, ROOT / name / "image.png"


def assess_light(rgb, box, n, z):
    """Choose locations from the image first. Hold the geometry readings out."""
    try:
        samples = list(scan(rgb))
    except ValueError:
        return dict(hint=None, checked={})
    result = dict(hint=hint(rgb, box), checked={})
    valid = subject_range(rgb, z, n)
    for name, (_, _, i, j), values in samples:
        common = valid[i,j].all(axis=0) & (n[i,j,2].min(axis=0) > .12)
        if common.sum() < MIN_SAMPLES:
            continue
        i,j = i[:,common],j[:,common]
        change = angle(n[i[::2],j[::2]],n[i[1::2],j[1::2]])
        excess = change[1] - .5*(change[0]+change[2])
        deficit = values[common]
        dark = deficit >= DARK
        result["checked"][name] = dict(
            samples=len(deficit), dark=int(dark.sum()), excess=median(excess),
            atDark=median(excess[dark]) if dark.sum() >= MIN_SAMPLES else None,
            elsewhere=median(excess[~dark]) if (~dark).sum() >= MIN_SAMPLES else None,
            rank=round(float(spearmanr(excess,deficit).statistic),4)
            if np.ptp(excess) and np.ptp(deficit) else None)
    return result


def distance(shape, centre):
    y,x = np.indices(shape)
    a,b,radius = centre
    dx,dy = x-a,b-y
    size = np.maximum(1e-12,np.hypot(dx,dy))
    return size/radius, np.stack((dx/size,dy/size,np.zeros_like(dx)),axis=-1)


def paired(orig, marked, r, out):
    use = (r < 2) & (r > .0001)
    if not (np.isfinite(orig[use]).all() and np.isfinite(marked[use]).all()
            and min(orig[use,2].min(), marked[use,2].min()) > 0):
        raise ValueError("Check clear foreground for extra mark")
    return orig[use], marked[use], r[use], out[use]


def bands(orig, marked, pixels):
    """Same three-pixel test annulus and full cost of replacing a wider strip."""
    test = np.abs(pixels) <= 3
    rows = []
    for width in (3,5,8,12,16,24):
        free = np.abs(pixels) <= width
        for order in (1,2):
            def error(values):
                d = angle(orig[free],values)
                return dict(centre=median(d[test[free]]), strip=median(d))
            rows.append(dict(width=width,order=order,n=int(free.sum()), original=error(marked[free]),
                estimate=error(unit(band_values(marked,free,order=order))),
                unchanged=error(unit(band_values(orig,free,order=order)))))
    return rows


def radial(n, out):
    return np.arctan2(np.sum(n*out,axis=-1),n[:,2])


def rotate(n, out, theta):
    """Rotate the normal's radial and camera components. Keep the tangent unchanged."""
    dot = (n*out).sum(axis=-1)
    result = n-dot[:,None]*out
    d = dot*np.cos(theta)+n[:,2]*np.sin(theta)
    result[:,2] = n[:,2]*np.cos(theta)-dot*np.sin(theta)
    return result+d[:,None]*out


def evaluate(rows):
    """Leave a whole exposure out. Never use any other case to calibrate these four."""
    edges = np.linspace(0.,2.,21)
    centres = (edges[1:]+edges[:-1])/2
    profiles, scores = {}, {}
    for key in SOURCES:
        a,b,r,out = rows[key]
        diff = radial(b,out)-radial(a,out)
        profiles[key] = [np.median(diff[(r>=l)&(r<h)]) for l,h in zip(edges,edges[1:])]
    for key,(a,b,r,out) in rows.items():
        training = [k for k in SOURCES if k != key]
        delta = np.median([profiles[k] for k in training],axis=0)
        theta = np.interp(r,[0,*centres,2.1],[0,*delta,0])
        estimate,placebo = rotate(b,out,-theta),rotate(a,out,-theta)
        def error(m):
            return dict(n=int(m.sum()),before=median(angle(a[m],b[m])),
                        after=median(angle(a[m],estimate[m])),unchanged=median(angle(a[m],placebo[m])))
        scores[key] = dict(training=training, patch=error(r<1.38), rim=error((r>.85)&(r<1.1)),
                           inside=error(r<.6), outside=error((r>1.1)&(r<1.6)))
    return dict(profilesDeg={k:np.degrees(v).round(5).tolist() for k,v in profiles.items()}, cases=scores)


def run():
    rows, light, provenance = {}, {}, {}
    for key,folder,path in controls():
        crop = read(folder / "fields.json")["regions"]["_crop"]
        with Image.open(path) as original:
            rgb = original.crop(crop["box"]).convert("RGB").resize(tuple(crop["size"]),Image.Resampling.LANCZOS)
        provenance[key] = digest(folder / "fields.npz")
        with np.load(folder / "fields.npz",allow_pickle=False) as data:
            base = unit(data["normal_crop"])
            z = data["pointmap_crop"][:,:,2]
            light[key] = assess_light(np.asarray(rgb),crop["box"],base,z)
            h,w = z.shape
            # Map integer centres of the original 1152 × 1536 input to the prediction grid.
            def radial_grid(y):
                return distance(z.shape,(.5*w+.5*w/crop["input"][0]-.5,
                                         y*h+.5*h/crop["input"][1]-.5,.05*w))
            if key in SOURCES:
                r,out = radial_grid(.53)
                marked = unit(data["normal_control"])
                rows[key] = paired(base,marked,r,out)
                if key == "feather":
                    gaps = bands(base,marked,(r-1)*(.05*w))
            if key == "even48":
                r,out = radial_grid(.48)
                for tag in ("Hard","Quarter","Half"):
                    rows["crop"+tag] = paired(base,unit(data["normal_"+tag]),r,out)
    other.job.check(other.BANK)
    provenance["frame"] = digest(other.BANK / "report.json")
    base = other.directions("base")
    r,out = distance(base.shape[:2], other.job.DISK)
    for tag in ("hard","fade"):
        rows["frame"+tag.title()] = paired(base,other.directions(tag),r,out)
    return dict(schema=1, fields=provenance,light=light,strip=gaps,radial=evaluate(rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    evidence = run()
    if args.check and read(PIN) != evidence:
        raise ValueError("Changed colour controls")
    atomic(RUN / PIN.name, encode(evidence))
    print(RUN / PIN.name)
