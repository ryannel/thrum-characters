"""Orthographic orientation chart with no character anatomy."""
import numpy as np
from PIL import Image
from .rig import VIEWS


SIZE=480
RADIUS=184
CAP=.14
FRONT=(224,40,47)
BACK=(32,80,209)
SIDE=(238,152,8)


def tile(view):
    # Intersect orthographic camera rays with a unit sphere, then evaluate
    # the stripes and spherical caps in the stationary object's coordinates.
    u=(np.arange(2*SIZE)+.5-SIZE)/(2*RADIUS)
    x,y=np.meshgrid(u,-u)
    d=1-x*x-y*y
    z=np.sqrt(np.maximum(0,d))
    a,b,c=np.moveaxis(np.stack((x,y,z),axis=-1)@view.basis,-1,0)
    grey=131+84*z+12*y+18*np.tanh(10*c)
    rgb=np.repeat(grey[...,None],3,axis=-1)
    rgb[abs(c)<.016]=(103,113,124)
    rgb[(abs(a)<.022)&(c>0)]=(183,37,43)
    rgb[(abs(a)<.022)&(c<0)]=(26,65,161)
    rgb[abs(b)<.025]=(0,138,121)
    # Keep a visible coloured rim on both exact side views.
    rgb[c>np.cos(.34)]=(183,37,43)
    rgb[-c>np.cos(.34)]=(26,65,161)
    for axis,colour in ((c,FRONT),(-c,BACK),(abs(a),SIDE)):
        rgb[axis>np.cos(CAP+.025)]=255
        rgb[axis>np.cos(CAP)]=colour
    rgb[d<0]=255
    return Image.fromarray(rgb.astype('uint8')).resize((SIZE,SIZE),Image.Resampling.LANCZOS)


def render():
    sheet=Image.new('RGB',(5*SIZE,2*SIZE),'white')
    for i,view in enumerate(VIEWS):
        sheet.paste(tile(view),(SIZE*(i%5),SIZE*(i//5)))
    return sheet


def check(sheet):
    """Check the final raster against analytic azimuth/elevation projection.
    Only fully visible cap centres are used. The limb markers still disambiguate
    the two profiles by the side on which red is visible.
    """
    if sheet.size!=(5*SIZE,2*SIZE) or sheet.mode!='RGB':
        raise ValueError('Expected ten RGB tiles')
    pixels=np.asarray(sheet).astype(int)
    errors=[]
    for i,view in enumerate(VIEWS):
        im=pixels[i//5*SIZE:(i//5+1)*SIZE,i%5*SIZE:(i%5+1)*SIZE]
        az,el=np.radians([view.azimuth,view.elevation])
        delta=[]
        for color,t in [(FRONT,az),(BACK,az-np.pi),(SIDE,az-np.pi/2 if np.sin(az)>0 else az+np.pi/2)]:
            y,x=np.where(np.max(abs(im-color),axis=2)<10)
            depth=np.cos(t)*np.cos(el)
            if depth<-.2:
                if len(x):
                    raise ValueError('Hidden marker visible')
                continue
            if depth<.2:
                if color==FRONT and (not len(x) or (x.mean()-SIZE/2)*np.sin(az)>0):
                    raise ValueError('Incorrect profile direction')
                continue
            if len(x)<500:
                raise ValueError('Missing marker')
            expected=RADIUS*np.cos(CAP)*np.array([-np.sin(t),np.cos(t)*np.sin(el)])
            centre=np.array([x.mean(),y.mean()])+.5-SIZE/2
            delta.append(float(np.linalg.norm(centre-expected)))
        if not delta or max(delta)>1:
            raise ValueError('Sphere orientation does not match '+view.name)
        errors.append(round(max(delta),4))
    return errors


def instruction(original):
    paragraphs=original.strip().split('\n\n')
    if len(paragraphs)!=5 or not paragraphs[2].startswith('The supplied image is a camera chart.'):
        raise ValueError('Unrecognised description prompt')
    paragraphs[2]=('The supplied image is a rotation chart. Each sphere gives only the camera direction for the matching photograph. '
                   'Red marks the forward direction through the nose, blue the back of the skull, gold the sides at the ears. '
                   'The green equator is the plane at eye height. Match the rotation in each cell, including the full turns away from camera. '
                   'In the last two views the red dot projects half a radius down and then half a radius up. Show the crown in view nine and the underside of the jaw in view ten. '
                   'Use her own human anatomy throughout. Preserve her proportions, subtle asymmetry and freckle pattern as the camera moves. '
                   'Output only clean photographs. Omit all spheres, markings, lines and coloured guides.')
    return '\n\n'.join(paragraphs)
