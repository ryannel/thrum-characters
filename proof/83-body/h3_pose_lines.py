"""One grey joint diagram in the same camera as the Open hands study.

Supply the stance without a competing face, trunk outline, waist or lighting.
Only extremities retain a silhouette, to preserve finger spread and contact.
The diagram is never a reference field for fitting.
"""
import numpy as np
from PIL import Image, ImageDraw

import h3_pose_study as study
from h3_realism import native_png
from h3_rig import raster,interp

WIDTH=1024


def diagram(angle=(0,0)):
    xyz,_=study.body(*study.POSES["open"])
    rest,tri,j,weights,parts=study.source()
    pose=study.joints(*study.POSES["open"])
    c,q,w,h=study.scene(xyz,angle,WIDTH)
    hit,b,_=raster(q,tri,w,h)
    yy,xx=np.nonzero(hit>=0)
    faces=hit[yy,xx]
    points=interp(rest,tri,faces,b[yy,xx])
    hands=parts["Left"][faces]|parts["Right"][faces]
    feet=points[:,1]<-7.32
    factor=3
    image=Image.new("L",(w*factor,h*factor),245)
    ink=ImageDraw.Draw(image)

    def xy(p):
        return tuple(np.rint((c.project(np.array([p]))[0,:2]+.5)*factor-.5).astype(int))

    def point(bone,i=0):
        m,d=pose[bone]
        return m@j[bone][i]+d

    def dot(p,r=11):
        u,v=xy(p)
        d=r*factor
        ink.ellipse((u-d,v-d,u+d,v+d),fill=62)

    def stick(a,b,width=18):
        ink.line((xy(a),xy(b)),fill=119,width=width*factor)

    neck=point("Neck")
    hip=(point("LeftUpLeg")+point("RightUpLeg"))/2
    stick(hip,neck)
    for side in study.SIDES:
        for pivot,bones in ((neck,("Arm","ForeArm","Hand")),(hip,("UpLeg","Leg","Foot"))):
            p=pivot
            for key in bones:
                end=point(side+key)
                stick(p,end)
                p=end
            for key in bones[:-1]:
                dot(point(side+key),13)
    # A head direction cue using the nose and bilateral eye and ear locations.
    # No face contour, cheek, mouth, orbital shape or brow appears.
    nose=np.array([0.,7.06,1.37])
    stick(neck,nose,10)
    for side in (-1,1):
        eye=np.array([.32*side,7.36,1.05])
        ear=np.array([.79*side,7.17,.23])
        stick(nose,eye,8)
        stick(eye,ear,8)
        dot(eye,9)
        dot(ear,6)
    for k in (neck,hip,nose):
        dot(k)
    layer=np.array(image.resize((w,h),Image.Resampling.LANCZOS))
    used=hands|feet
    layer[yy[used],xx[used]]=106
    return Image.fromarray(layer).convert("RGB")


def payload():
    return native_png(diagram())
