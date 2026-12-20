"""Directional skin texture under a patch of changing light. No hairs."""
import cv2
import numpy as np
from facial_growth import fixture


def draws(samples,seed):
    rng=np.random.default_rng(seed+77)
    for p in samples:
        yield dict(**p,angle=int(rng.choice([0,31,90,142])),peak=float(rng.uniform(11,28)),
                   amplitude=int(rng.choice([40,55,-38,0])),side=int(rng.choice([-1,1])),
                   length=float(rng.uniform(1,1.9)),span=int(rng.choice([20,26,38,51])))


def cheek(seed,scale,lighting,angle,peak,amplitude,side,length,span):
    """Change orientation, exposure, position, grain and sampling phase."""
    rgb,points,truth=fixture('bare',seed,lighting)
    y,x=np.indices(rgb.shape[:2],dtype='f')
    noise=np.random.default_rng(seed+121).normal(size=x.shape).astype('f')
    oriented=cv2.GaussianBlur(noise,(0,0),sigmaX=.5,sigmaY=length)
    if angle:
        matrix=cv2.getRotationMatrix2D((360,290),angle,1)
        oriented=cv2.warpAffine(oriented,matrix,(720,580),flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_REFLECT)
    oriented/=np.std(oriented)
    band=np.exp(-(((x-360)*side-200+.38*(y-177))/span)**2-((y-189)/58.)**2)
    raw=rgb.astype('f')+(amplitude*band+(2.8+peak*band)*oriented)[:,:,None]
    rgb=np.uint8(raw.clip(0,255))
    if scale!=1:
        rgb=cv2.resize(rgb,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
        points=(points+.5)*scale-.5
    return rgb,points,truth
