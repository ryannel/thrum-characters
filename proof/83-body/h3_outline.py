"""Fit the recorded silhouette separately from the joint fit and requested camera.

The geometry here is only a bracket derived from the three anchor cameras.
Never pass it to the sequential solver. A low overlap can mean a poor bracket,
a pose change, a bad mask or a change of shape.
"""
import argparse
from dataclasses import replace

import cv2
import numpy as np

from h3_angles import rotation_check
from h3_colour import interior_figure, pigment


def silhouette(rgb, *, legacy=False):
    """Use colour alone. Keep real gaps between limbs, including finger gaps."""
    m = interior_figure(rgb)
    if legacy is not True:
        # A soft blue transition crosses neutral grey. It can disconnect a
        # whole blue island before the largest-component test. Reconnect
        # dark, desaturated colour only next to pigment, never the floor.
        ink = pigment(rgb)
        r = max(2, round(.019*len(m)))
        near = cv2.dilate(ink.astype('uint8'),cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))).astype(bool)
        dim = rgb.max(2)<198
        if legacy!="pigment":
            # A bright violet transition has a green deficit even where
            # the red and blue channels are nearly equal.
            violet = rgb[:,:,0].astype(int)-rgb[:,:,1]>5
            dim |= violet & (rgb[:,:,1]<212)
        candidate = m | ink | (near & dim)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype('uint8'))
        m = labels==(1+stats[1:,4].argmax())
    _, labels, stats, _ = cv2.connectedComponentsWithStats((~m).astype('uint8'))
    small = stats[labels,4] < 21
    if legacy is not True:
        inside = np.unique(labels[ink & ~m])
        outer = np.unique(np.r_[labels[0],labels[-1],labels[:,0],labels[:,-1]])
        holes = np.setdiff1d(inside,outer)
        # Only enclosed, coloured holes. Background between legs or arms
        # can be enclosed too, so never flood fill every interior region.
        small |= np.isin(labels,holes)&(rgb.max(2)<210)
    return m | small


def compare(frame, pins, proxy, cache=None, *, legacy=False):
    from h3_body import describe, read_view, Camera, orbit, iou
    from h3_publish import bank
    from raster import raster
    from sculpt.calibrate import search
    spec = describe(frame['job'], pins)
    v, rgb, _ = read_view(spec)
    fg = silhouette(rgb,legacy=legacy)
    y,x = np.where(fg)
    v = replace(v, foreground=fg, valid=v.valid & fg, camera=Camera(
        orbit(*spec['angle']), np.ptp(y)/spec['span'],
        [(x.min()+x.max())*.5,(y.min()+y.max())*.5,0]))
    yaw, pitch = spec['angle']
    candidate = frame['camera']
    # Search around multiple basins. The loss is entirely silhouette based.
    # Never infer the sign of a profile from a left/right-symmetric mask alone.
    seeds = [(yaw,pitch), (candidate['yaw'],candidate['pitch'])]
    if abs(pitch)>0:
        seeds.append((yaw,0))
    best = None
    h,w = fg.shape
    for seed in dict.fromkeys(seeds):
        trial, info = search(v,seed,proxy)
        q = trial.camera.project(proxy.xyz)
        shape = raster(q,proxy.faces,w,h)[0]>=0
        score = iou(fg,shape)
        if best is None or score>best[0]:
            best = (score,shape,info)
    score, shape, info = best
    delta = outline_error(fg,shape)
    if cache is not None:
        overlay = np.full_like(rgb,23)
        overlay[shape & ~fg] = [63,147,255]
        overlay[fg & ~shape] = [255,135,47]
        overlay[shape & fg] = [81,147,143]
        frame['images']['outlineFit'] = bank.image(cache,overlay)
        frame['placement']['outlineFit'] = [0,0,*frame['size']]
    a,b = info['angle']
    return dict(yaw=round(float((a+180)%360-180),1),pitch=round(float(b),1),
                iou=round(float(score),4),zoom=round(float(info['zoom']),4),
                height=int(np.ptp(y)+1), **delta)


def outline_error(measured, model):
    if (measured.shape != model.shape or measured.ndim!=2 or
            not measured.any() or not model.any()):
        raise ValueError('Expected two nonempty registered masks')
    def boundary(m):
        return m & ~cv2.erode(m.astype('uint8'),np.ones((3,3),'uint8')).astype(bool)
    def error(a,b):
        return cv2.distanceTransform((~a).astype('uint8'),cv2.DIST_L2,5)[b]
    f,p = boundary(measured),boundary(model)
    d = np.r_[error(f,p),error(p,f)]
    return dict(medianPx=round(float(np.median(d)),2),
                p90Px=round(float(np.percentile(d,90)),2))


def diagnose(frames, book, cache=None, *, legacy=False):
    from h3_body import read, HERE
    from h3_projection import scan, volume
    cast = read(HERE/'orla-orbit.json')
    pins = book['files']
    coarse = volume(scan(cast,pins),step=.009)
    front, = [f for f in frames.values() if f['study']['view']=='front']
    for frame in frames.values():
        frame['shapeFit'] = compare(frame,pins,coarse,cache,legacy=legacy)
        frame['turnCheck'] = rotation_check(front['joints'],frame['joints'])


if __name__ == '__main__':
    from h3_body import read
    from h3_publish import bank, INDEX
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('chapter',nargs='+')
    book = read(INDEX)
    seen = {}
    for name in parser.parse_args().chapter:
        record = read(bank.REVIEW/(book['published'][name]+'.json'))
        for f in record['frames'].values():
            seen[f['job']] = f
    diagnose(seen, book)
    for label,frame in seen.items():
        print(label, frame['shapeFit'])
