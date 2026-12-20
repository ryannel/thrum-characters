"""A lighting fallback derived from one portrait and its own 2-D landmarks.

Use only a broad support for the photometer. No segmentation service, prior
sculpt, retouched reference, or 3-D projection is needed. The input to the
generator remains a single photograph. The original always anchors the solve.
"""
import cv2
import numpy as np
from PIL import Image
from banana import publish, sha
from capture_light import landmarks
from .capture import read
from .illumination import balance


def frontal(path):
    with Image.open(path) as image:
        if image.format not in ('PNG','JPEG','WEBP') or image.getexif().get(274,1)!=1:
            raise ValueError('Use an upright PNG, JPEG or WebP portrait')
        colour = np.array(image.convert('RGB'))
    p = np.asarray(landmarks(colour),float)
    if p.shape!=(478,2) or not np.isfinite(p).all():
        raise ValueError('A frontal portrait with both eyes visible is required')
    return colour,p


def support(shape,p):
    labels = np.zeros(shape,np.uint8)
    def mark(points,colour):
        hull = cv2.convexHull(np.rint(points).astype('i'))
        cv2.fillConvexPoly(labels,hull,colour)
    mark(p,(255,0,0))
    for ids in ((33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246),
                (263,249,390,373,374,380,381,382,362,398,384,385,386,387,388,466),
                (61,40,37,0,267,270,291,321,314,17,84,91)):
        mark(p[list(ids)],(0,255,0))
    return labels


def conditioned(original,folder,*,create=False,meter_mask=None):
    """Reproduce and verify the exact pixels before every use."""
    colour,p = frontal(original)
    inputs = {original.name:sha(original)}
    if meter_mask is None:
        labels = support(colour.shape,p)
    else:
        # Use just the skin labels of this exact portrait for the exposure
        # meter. Reproduce the landmark precision of the saved label study.
        # Only the resulting single portrait is sent to the provider.
        from clay.observations import checked
        if meter_mask.name == original.name:
            raise ValueError('Choose a separately labelled mask of this portrait')
        inputs[meter_mask.name] = checked(meter_mask,original)
        with Image.open(meter_mask) as image:
            if image.format != 'PNG' or image.size != colour.shape[1::-1]:
                raise ValueError('Expected a registered PNG skin mask')
            labels = np.asarray(image.convert('RGB'))
        p = p.round(4)
    corrected,record = balance(colour,p,labels)
    if not record['applied'] or record['final']['flags']:
        raise ValueError('No verified improvement in source exposure')
    target = folder/'illumination.png'
    proof = dict(inputs=inputs,exposure=record)
    if create and not target.exists():
        publish(target,Image.fromarray(corrected),proof.copy())
    actual = read(target.with_suffix('.json'))
    with Image.open(target) as image:
        if (actual.get('sha256')!=sha(target) or any(actual.get(k)!=v for k,v in proof.items())
                or not np.array_equal(np.asarray(image),corrected)):
            raise ValueError('Different source or altered exposure correction')
    return target
