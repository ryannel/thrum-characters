"""Compare simultaneous depth and direction agreement on the exported mesh."""
import numpy as np
from scipy import fft, ndimage

import h3_sample_audit as audit
from h3_sample_review import front, read_build, HOME
from depth.rays import face_geometry


def bands(levels):
    return [int((levels <= k).sum()) for k in range(3)]


def simultaneous(pixels):
    """Use the worse bin per ray. Keep missing targets in the denominator."""
    if pixels.dtype != np.uint8 or np.any(pixels > 35):
        raise ValueError("Check packed depths and angles")
    bits = pixels[pixels >= 4] - 4
    return np.maximum(bits & 3, (bits >> 2) & 3)


def ripple(z, mask):
    """Diagonal period-eight energy in the interior, in µm RMS.

    On this two-times grid, four native samples span eight grid intervals.
    Winsorize the mixed difference for the spectrum only, to prevent a few
    silhouette or occlusion jumps dominating a weak repeated signal.
    The band includes real structure. Never subtract it from a fit.
    """
    core = ndimage.minimum_filter(mask, 17, mode="constant")
    use = core[1:,1:] & core[:-1,:-1] & core[1:,:-1] & core[:-1,1:]
    if not use.any():
        raise ValueError("No common interior for phase check")
    mixed = np.diff(np.diff(z.astype(float),axis=0),axis=1)*1.e6
    bound = np.percentile(np.abs(mixed[use]), 95)
    h = np.where(use, mixed.clip(-bound,bound), 0.)
    fy,fx = [np.abs(np.abs(fft.fftfreq(fft.next_fast_len(s)))-.125)<.02 for s in h.shape]
    spectrum = np.abs(fft.fft2(h,s=(len(fy),len(fx))))**2
    energy = spectrum[np.ix_(fy,fx)].sum()/spectrum.size
    return dict(count=int(use.sum()), bandUm=round(float(np.sqrt(energy/use.sum())),5),
                totalUm=round(float(np.sqrt(np.mean(h[use]**2))),5))


def jumps(z, mask, valid):
    """Largest axial step incident to unsupported and measured samples."""
    maxima = {}
    for axis in (0,1):
        a,b = [np.swapaxes(x,axis,0) for x in (mask,valid)]
        inside = a[1:] & a[:-1]
        measured = b[1:] & b[:-1]
        step = np.abs(np.diff(np.swapaxes(z,axis,0).astype(float),axis=0))
        for name,part in (("measured",measured),("fringe",inside & ~measured)):
            if not part.any():
                continue
            ij = np.unravel_index(np.where(part,step,-1).argmax(),step.shape)
            value = round(float(step[ij])*1000,4)
            if value > maxima.get(name,{}).get("mm",-1):
                xy = ij if axis else ij[::-1]
                maxima[name] = dict(mm=value,xy=list(map(int,xy)),axis="xy"[1-axis])
    return maxima


def score(cache, v, item, other, *, projection=None):
    row,mesh,_ = front.restore(item)
    hit,_,z = v.render(mesh.xyz,mesh.faces)
    domain = v.foreground if projection is None else projection
    if not np.array_equal(hit>=0,domain) or (domain&~v.foreground).any():
        raise ValueError("Changed original foreground")
    normal = face_geometry(mesh.xyz,mesh.faces)[0]
    data,counts = front.quality.classify(v,hit,z,normal,row["stats"]["views"]["Front"])
    token = item["build"]
    qa = read_build(HOME,item["quality"])
    field = qa["steps"][token]["Front"]
    if any(item[k]!=x or field[k]!=x for k,x in counts.items()):
        raise ValueError("Different scoring rays")
    levels = simultaneous(data[v.valid])
    combined = bands(levels)
    if any(record.get("both",combined)!=combined for record in (item,field)):
        raise ValueError("Different simultaneous scores")
    field["both"] = item["both"] = combined
    for window in qa["windows"][token]["Front"].values():
        a,b,c,d = window["box"]
        expected = front.quality.window_counts(data,v.valid,window["box"])
        combined = bands(simultaneous(data[b:d,a:c]))
        if "both" in window:
            expected["both"] = combined
        if window != expected:
            raise ValueError("Changed region")
        window["both"] = combined
    item["quality"] = audit.sealed(cache,qa)
    seen = v.valid & domain
    if len(levels)!=int(seen.sum()) or levels.size==0:
        raise ValueError("Wrong number of scored rays")
    repeated,offset = front.quality.bins(z[seen]-other[seen],front.quality.DEPTH)
    delta = np.abs(z[seen]-v.z[seen])
    y,x = np.nonzero(seen)
    worst = delta.argmax()
    removed = {} if projection is None else dict(outlineMissing=int((v.foreground&~domain).sum()),
                                                  measuredMissing=int((v.valid&~domain).sum()))
    return dict(build=token,mesh=row["glb"],**counts,**removed,both=item["both"],offset=offset,
                allThree=bands(np.maximum(levels,repeated)),ripple=ripple(z,seen),
                steps=jumps(z,domain,seen),bendMetres=round(row["stats"]["bends"]["metres"],5),
                worstMm=round(1000*float(delta[worst]),4),worstXY=[int(x[worst]),int(y[worst])])
