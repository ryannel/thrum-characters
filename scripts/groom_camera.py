"""Audit and replay the viewer camera relative to the neutral eye centre.

A side preset centres the current groom and scales by its bounds. Matching
lens and yaw alone lets a shorter haircut change both framing and scale.
"""
import math

LENGTHS={'position':3,'target':3,'quaternion':4,'projection':16}


def check(camera):
    if not isinstance(camera,dict) or camera.keys()!=LENGTHS.keys():
        raise ValueError('Missing groom camera. Record both sets with hair_transmission.py')
    for key,n in LENGTHS.items():
        a=camera[key]
        if (not isinstance(a,list) or len(a)!=n or
            not all(type(v) in (float,int) and math.isfinite(v) for v in a)):
            raise ValueError('Invalid groom camera '+key)
    if (abs(math.hypot(*camera['quaternion'])-1)>1.e-9 or
            math.dist(camera['position'],camera['target'])<1.e-6 or
            min(camera['projection'][0],camera['projection'][5])<=0):
        raise ValueError('Degenerate groom camera')
    return camera


def match(a,b):
    # The round trip adds and subtracts an eye position in metres.
    # This permits floating point noise, well below a pixel in a close-up.
    check(a)
    check(b)
    for k in LENGTHS:
        if max(abs(x-y) for x,y in zip(a[k],b[k]))>1.e-10:
            raise ValueError('Different groom camera '+k+'. Replay with --camera-from')


def cameras(report,expected,angles):
    for key,value in expected.items():
        if report[key]!=value:raise ValueError('Different groom capture '+key)
    poses={}
    for view in report['views']:
        angle=view['angle']
        cam=check(view.get('camera'))
        if angle in poses:match(poses[angle],cam)
        poses[angle]=cam
    if not set(angles)<=poses.keys():
        raise ValueError('Missing angle in groom camera recording')
    return poses
