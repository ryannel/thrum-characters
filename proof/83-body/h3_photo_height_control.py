"""Test a radial depth hypothesis against paired observations and reject incomplete flanks.

Use only measured heights. This script writes scores, never a modified front.
"""
import argparse

import numpy as np
from scipy import ndimage

from h3_photo_controls import controls, e
from h3_photo_checks import conditions
from h3_photo_maps import OUT, HERE, read, sha, write_report
from h3_photo_validation import verified
from depth.photo_fields import mosaic, rims

PIN = "photo-height-control.json"
SCALES = {"wide":1.,"compact":.375}


def profile(z,centre,radii,scale):
    """Measure departures from the smooth radial trend on each of 720 spokes."""
    if (z.ndim!=2 or radii.shape!=(720,) or np.min(radii)<=0 or not np.isfinite(radii).all()
            or scale not in SCALES.values()):
        raise ValueError("Check probe")
    a,b = centre
    t = np.linspace(-.512,.512,129)
    phi = np.arange(len(radii))*2*np.pi/len(radii)
    dist = radii[:,None]+np.median(radii)*t[None,:]*scale
    u,v = a+np.cos(phi)[:,None]*dist,b+np.sin(phi)[:,None]*dist
    live = np.isfinite(z)&(z!=0)
    valid = ndimage.map_coordinates(live.astype(float),(v,u),order=1)>.999999
    ok = valid.all(axis=1)
    report = dict(complete=int(ok.sum()),trigger=False)
    if not ok.all():
        return None,report
    values = ndimage.map_coordinates(z.astype(float),(v,u),order=1)
    outer = abs(t)>=.32
    design = np.vander(t,4)
    baseline = design@np.linalg.pinv(design[outer])
    residual = values-values[:,outer]@baseline.T
    sectors = np.median(residual.reshape(12,-1,len(t)),axis=1)
    curve = np.median(sectors,axis=0)
    drift = np.median(abs(sectors-curve),axis=0)
    near = abs(t)<.14
    noise = max(1.e-10,np.median(drift[near])+.5*np.median(drift[abs(t)>.39]))
    idx = np.flatnonzero(near)[np.argmax(abs(curve[near]))]
    peak = curve[idx]
    ratio = abs(peak)/noise
    same = int(np.sum(sectors[:,idx]*np.sign(peak)>0))
    excess = np.median(abs(curve[abs(t)<.055]))-np.median(abs(curve[(abs(t)>.18)&(abs(t)<.25)]))
    visible = excess>abs(peak)/3 and abs(t[idx])<=.08 and ratio>=1.5 and same>=9
    report.update(peak=round(float(peak),9),offset=round(float(t[idx]*scale),4),
                  ratio=round(float(ratio),3),same=same,contrast=round(float(excess),9),trigger=bool(visible))
    if not visible:
        return None,report
    # Return only a one-dimensional hypothesis. Test it on the earlier controls.
    kernel = np.cos(np.linspace(-1,1,7)*np.pi/2)**2
    pulse = np.convolve(curve,kernel/kernel.sum(),mode="same")
    return (t*scale,pulse*mosaic.smoothstep((.32-abs(t))/.20)),report


def paired(a,b,pos):
    cx,cy,r = pos
    if a.shape!=b.shape:
        raise ValueError("Use the same image coordinates")
    extent = int(np.ceil(1.7*r))
    left,top = int(cx)-extent,int(cy)-extent
    roi = np.s_[top:top+2*extent+1,left:left+2*extent+1]
    clear,marked = a[roi],b[roi]
    centre = cx-left,cy-top
    rho,_ = e.distance(clear.shape,(*centre,r))
    outside = rho>1.55
    gain,bias = np.polyfit(marked[outside],clear[outside],1)
    pts = abs(rho-1)<.135

    def score(estimate):
        diff = estimate*gain+bias-clear
        g = np.hypot(*np.gradient(diff))
        return np.round([np.median(abs(diff[pts])),np.median(g[pts]),np.percentile(g[pts],95)],10).tolist()

    result = dict(before=score(marked))
    radii = np.full(720,r)
    for name,scale in SCALES.items():
        _,placebo = profile(clear,centre,radii,scale)
        pulse,detector = profile(marked,centre,radii,scale)
        proposal = marked if pulse is None else marked-np.interp(rho-1,*pulse,left=0,right=0)
        result[name] = dict(after=score(proposal),probe=detector,placebo=placebo)
    return result


def compare():
    tests = {k:paired(a,b,pos) for k,a,b,pos in controls("pointmap")}
    field = verified("adaptive","depth")
    current = {}
    for key,(a,b),mark in conditions():
        if key=="lower":
            continue
        centre = ndimage.center_of_mass(mark)[::-1]
        radii = rims.rays(mark,centre)
        pad = 145
        area = np.s_[b-pad:b+len(mark)+pad,a-pad:a+mark.shape[1]+pad]
        current[key] = {name:profile(field[area],np.asarray(centre)+pad,radii,scale)[1]
                        for name,scale in SCALES.items()}
    return dict(schema=1,field=sha(OUT/"adaptive/depth.npy"),tests=tests,current=current)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    evidence = compare()
    if args.check:
        if evidence!=read(HERE/PIN):
            raise ValueError("Check depth control response")
    else:
        write_report(OUT/PIN,evidence)
    for name in SCALES:
        rows = list(evidence["tests"].values())
        print(name,"complete on target",[v[name]["complete"] for v in evidence["current"].values()],
              "control detections",sum(v[name]["probe"]["trigger"] for v in rows),
              "false alarms",sum(v[name]["placebo"]["trigger"] for v in rows))
