"""Segmental heads, actual masonry openings, sash bars and balcony ironwork."""

from math import cos,sin,pi,ceil
from ..geometry import rectangle


def arch(box,t):
    x,z,w,h=box
    return (x+w*.5*t,z+h-.155*t*t)


def outline(box):
    x,z,w,h=box
    return [(x-w*.5,z),(x+w*.5,z)]+[arch(box,1-i/8) for i in range(17)]


def surround(s,box):
    p=s.plan
    x,z,w,h=box
    a,b=x-w/2,x+w/2
    s.select("Architrave",.003)
    for extra,y,projection,width,mat in [
        (.076,-.023,.085,.151,p.wall),(.154,-.009,.12,.028,"BathStone"),
        (.044,-.059,.031,.023,"BathStone")]:
        band=[(a-extra,z),
              *[(x+t*(w+.0+extra*2)*.5,v+extra) for t,v in
                 ((j/8,arch(box,j/8)[1]) for j in range(-8,9))],(b+extra,z)]
        for u,v in zip(band,band[1:]):
            s.bar(mat,u,v,y,width,projection)
    s.box("BathStone",x,-.021,z-.042,w+.41,.302,.084)
    s.box(p.wall,x,-.016,z-.105,w+.29,.196,.054)
    # Paterae are raised circular ornaments on the two uprights and over the head.
    s.select("Roses")
    discs=[(u,z+(h-.24)*t) for u in (a-.085,b+.085) for t in (.11,.49,.87)]
    discs.extend((u,v+.08) for u,v in (arch(box,t) for t in (-.87,-.443,0,.443,.87)))
    for u,v in discs:
        s.rod("BathStone",(u,-.052,v),(u,-.092,v),.06,12)
        s.rod("Plaster",(u,-.092,v),(u,-.101,v),.031,9)


def window(s,box,level):
    x,z,w,h=box
    a,b=x-w/2,x+w/2
    surround(s,box)
    s.select("Glass")
    rim=outline(box)
    s.mesh("Glazing",[(u,.155,v) for u,v in rim],[tuple(range(len(rim)))])
    s.windows.append(dict(center=(x,.155,z+h*.5),width=w,height=h,layer=s.level,node=s.key,front=True))
    s.select("Frames",.002)
    for j in range(5):
        u,v=arch(box,j*.5-1)
        if j in (0,4):u+=.026 if not j else -.026
        s.block("Ivory",u-.027,u+.027,.026,.153,z,v-.015)
        s.block("Ivory",u-.012,u+.012,.004,.03,z+.028,v-.038)
    for j in range(16):
        lo,hi=rim[2+j:4+j]
        s.bar("Ivory",(lo[0],lo[1]-.027),(hi[0],hi[1]-.027),.093,.055,.12)
    bars=(.013,.228,.454,.679,.845) if level==1 else (.015,.312,.578,.805)
    for f in bars:
        s.box("Ivory",x,.098,z+max(.029,f*h),w-.07,.087,.055 if f<.04 or f==.454 else .022)
    # A deep light well produces real parallax through the divided panes.
    s.select("Interior")
    warm=(s.plan.index+level*3)%5 in (0,2)
    s.block("RoomHoney" if warm else "RoomAmber",a-.12,b+.12,1.27,1.32,z-.025,z+h+.035)
    for u in (a,b):
        s.block("Ink",u-.03,u+.03,.305,1.27,z,z+h)
    s.box("DarkOak",x,.761,z-.018,w,.941,.041)
    s.box("Display",x,.769,z+h+.004,w,.96,.027)
    for sign in (-1,1):
        frac=.083+.041*((s.plan.index+sign+level)%4)
        width=w*frac
        for j in range(6):
            u=x+sign*(w*.5-(j+.5)*width/6)
            s.box("Curtain" if warm else "Linen",u,.43+.025*(j%2),z+h*.5,width/5.5,.052,h)
    if warm:
        s.rod("Brass",(x,.83,z+h*.69),(x,.83,z+h),.009,6)
        s.turned("Light",x,.83,[(z+h*.641,.119),(z+h*.698,.082)],10)
        s.light(x,.79,z+h*.62,27,.22)


def balcony(s,box):
    x,z,w,h=box
    span=w+.358
    back=-.047
    front=-.459
    a,b=x-span*.5,x+span*.5
    bottom=z-.058
    s.select("Iron",.002)
    s.block("Balcony",a-.031,b+.031,front-.058,.011,bottom-.107,bottom)
    for u in (a+.144,b-.144):
        with s.along((u+.025,front),(u+.025,0)):
            s.bar("Balcony",(.06,bottom-.082),(.407,bottom-.311),.022,.042,.044)
    for start,end in [((a,back),(a,front)),((a,front),(b,front)),((b,front),(b,back))]:
        with s.along(start,end) as length:
            n=ceil(length/.204)
            for rise,thick in ((.09,.025),(.237,.018),(.856,.027),(.975,.048)):
                s.box("Balcony",length*.5,0,bottom+rise,length+.012,.046 if rise>.9 else .023,thick)
            for j in range(n+1):
                u=length*j/n
                s.box("Balcony",u,0,bottom+.49,.025 if j%4==0 else .015,.022,.98)
                if j%4==0:
                    s.turned("Balcony",u,0,[(bottom+.11,.026),(bottom+.175,.037),(bottom+.26,.019)],6)
                if j==n:continue
                center=length*(j+.5)/n
                for sign in (-1,1):
                    edge=center+sign*.413*length/n
                    s.bar("Balcony",(center,bottom+.229),(edge,bottom+.55),0,.014,.017)
                    s.bar("Balcony",(edge,bottom+.55),(center,bottom+.849),0,.014,.017)
                s.rod("Balcony",(center,-.013,bottom+.55),(center,.009,bottom+.55),.034,7)
    if s.plan.lot["plants"]:
        from .wares import flowerpot
        for j,u in enumerate((a+.264,b-.264)):
            flowerpot(s,u,-.236,bottom,.61 if j else .42,s.plan.index+j)
    if not s.plan.lot["trellis"]:return
    s.select("Trellis")
    for start,end in [((a,back),(a,front)),((b,front),(b,back))]:
        with s.along(start,end) as length:
            top=z+h+.024
            for u in (0,length):
                s.box("Balcony",u,0,(bottom+top)/2,.057,.058,top-bottom)
            # Clip both sets of diagonals to the rectangular iron frame.
            for j in range(-4,ceil((top-bottom)/.166)+1):
                base=bottom+j*.166
                left=max(0,bottom-base)
                right=min(length,top-base)
                if left>=right:continue
                for k in (0,1):
                    s.bar("Balcony",(abs(k*length-left),base+left),(abs(k*length-right),base+right),0,.019,.016)
    s.block("Balcony",a-.051,b+.051,front-.04,0,z+h,z+h+.072)


def upper(s):
    p=s.plan
    s.level="House"
    s.select("Wall")
    openings=[row[0] for row in p.lot["floors"]]
    s.prism(p.wall,rectangle(.002,p.w-.002,p.course,p.height),0,.312,
            [outline(box) for box in openings])
    for i,box in enumerate(openings,1):
        s.level="F"+str(i)
        window(s,box,i)
        if i==1:balcony(s,box)
    s.level="House"
    s.select("Coping",.004)
    for u in (.088,p.w-.088):
        s.block(p.wall,u-.082,u+.082,-.103,.035,p.course,p.height+.17)
    for offset,depth,rise in ((-.035,.106,.08),(.054,.179,.1),(.172,.234,.135)):
        s.box("BathStone",p.w*.5,0,p.height+offset,p.w-.002,depth*2,rise)
    s.select("Rainwater")
    x=p.w-.203
    s.rod("Balcony",(x,-.089,p.course+.023),(x,-.089,p.height-.173),.048,9)
    s.turned("Balcony",x,-.089,[(p.height-.321,.047),(p.height-.112,.102),(p.height-.052,.111)],9)
    for k in (1.28,3.8):
        s.rod("Iron",(x,-.089,p.course+k),(x,-.089,p.course+k+.049),.062,9)
