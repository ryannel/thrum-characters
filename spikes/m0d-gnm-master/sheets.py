"""Reopen both files and light the two deliverable contact sheets in Cycles."""
import sys
import bpy
import numpy as np
from PIL import Image,ImageFont,ImageDraw
from foundation import CACHE,OUT,dump,sha
from asset import PARTS,MASTER,RUNTIME
from master import activate,shader,chair,collection
from readback import open_runtime
from recast import activate as activate_runtime
from studio import set_stage,render
from score import PERFORM as A, REPLACE as B

# Each camera is (action, frame, crop, view azimuth, elevation, relative key, label).
VIEWS={
    'clay':[
        (A,0,'full',-61,15,-58,'Seated'),
        (A,33,'full',75,6,44,'Weight shift'),
        (A,68,'full',-143,12,-73,'Extension'),
        (A,146,'full',31,13,57,'Stride'),
        (B,75,'full',-37,6,-45,'Arm cue'),
        (A,226,'wire',50,10,-55,'Neck loops'),
        (B,80,'scapula',-160,15,68,'Shoulder blade'),
        (B,30,'head',24,-9,-41,'Turn'),
        (A,305,'head',-48,9,49,'Open jaw'),
        *[(B,61,'collar',15,-8,key,'Neck') for key in (-77,0,77)]],
    'dressed':[
        (A,0,'full',64,10,-54,'Seated'),
        (A,40,'full',-39,19,59,'Rise'),
        (A,112,'full',-78,5,45,'First step'),
        (A,178,'full',148,10,-67,'Stride'),
        (B,93,'full',-19,9,-45,'Arm cue'),
        (B,43,'head',137,23,-59,'Hairline'),
        (A,279,'head',-24,8,56,'Address'),
        (A,305,'head',19,-6,-45,'Open jaw'),
        (A,317,'head',-56,11,-66,'Rounded vowel'),
        *[(A,389,'bust',22,4,key,'Smile') for key in (-77,0,77)]]
}
SIZES=[(544,836)]*5+[(683,600)]*4+[(914,516)]*3

def topology(scene,body):
    # Draw the authored quad edges on the evaluated mesh. Exclude runtime diagonals.
    m=body.data
    rows=np.empty(len(m.vertices),'i')
    m.attributes['NeckRow'].data.foreach_get('value',rows)
    dg=bpy.context.evaluated_depsgraph_get()
    surface=body.evaluated_get(dg).data
    v=np.empty((len(rows),3),'f')
    surface.vertices.foreach_get('co',v.ravel())
    n=np.empty_like(v)
    surface.vertices.foreach_get('normal',n.ravel())
    edges=np.empty((len(m.edges),2),'i')
    m.edges.foreach_get('vertices',edges.ravel())
    limits=(rows[edges]>=0).all(1)
    rings=(rows[edges[:,0]]==rows[edges[:,1]])
    for tag,mask,radius,rgb in [('Longitudinal',~rings,.00021,[.036,.058,.069]),
                                ('Cross section',rings,.00036,[.42,.121,.046])]:
        data=bpy.data.curves.new(tag,'CURVE')
        data.dimensions='3D'
        data.bevel_depth=radius
        data.bevel_resolution=1
        data.resolution_u=1
        for i,j in edges[mask&limits]:
            path=data.splines.new('POLY')
            path.points.add(1)
            for pt,k in zip(path.points,(i,j)):
                pt.co=(*(v[k]+n[k]*.00015),1.)
        data.materials.append(shader(tag,dict(color=rgb,rough=.63)))
        scene.collection.objects.link(bpy.data.objects.new(tag,data))
    return [bpy.data.objects[k] for k in ('Longitudinal','Cross section')]

def clay(objs):
    pigment=shader('Stone',dict(color=[.48,.442,.397],rough=.61))
    suit=shader('Slip',dict(color=[.325,.332,.341],rough=.72,double=True))
    for k,obj in objs.items():
        if k in ('Hair','Lashes','Brows','CorneaLeft','CorneaRight'):
            obj.hide_render=True
            continue
        obj.data.materials.clear()
        obj.data.materials.append(suit if k in ('Knit','Trousers') else pigment)

def path(mode,i):return CACHE/f'{mode}-{i:02}.png'
def plates(mode,indices):
    if mode=='clay':
        bpy.ops.wm.open_mainfile(filepath=str(MASTER),load_ui=False,use_scripts=False)
        arm=bpy.data.objects['Deform']
        objs={k:bpy.data.objects[k] for k in PARTS}
        clay(objs)
        furniture=bpy.data.collections['Set · authoring only']
        switch=activate
    else:
        arm,objs=open_runtime()
        furniture=collection('Reference chair',bpy.context.scene.collection)
        chair(furniture)
        switch=lambda name:activate_runtime(arm,objs,name)
    scene=bpy.context.scene
    camera,lamps=set_stage(scene)
    scene.render.threads_mode='FIXED'
    scene.render.threads=8
    for i in indices:
        name,f,tag,angle,tilt,key,label=VIEWS[mode][i]
        switch(name)
        scene.frame_set(f)
        scene.view_layers[0].update()
        furniture.hide_render=(name!=A or f>50)
        for k in ('Knit','Trousers'):objs[k].hide_render=mode=='clay' and tag in ('wire','collar','scapula','head')
        wires=topology(scene,objs['Body']) if tag=='wire' else []
        print(mode,i,name,f,tag,flush=True)
        render(scene,camera,lamps,arm,tag,(f,angle,tilt,key),path(mode,i),SIZES[i],12 if i<5 else 20)
        for obj in wires:obj.hide_render=True
    bpy.ops.wm.read_factory_settings(use_empty=True)

def contact(mode):
    # Captions sit outside the untouched Cycles plates.
    w=2864
    h=2476
    paper='#11191f'
    tile='#1d282f'
    ink='#f2f4f2'
    faint='#b1c1c7'
    accent='#f3af7f' if mode=='clay' else '#7cdcca'
    canvas=Image.new('RGB',(w,h),paper)
    pen=ImageDraw.Draw(canvas)
    def draw(at,string,size,color,weight=5,anchor='lm'):
        file='/System/Library/Fonts/Avenir Next.ttc'
        try:font=ImageFont.truetype(file,size,index=weight)
        except OSError:font=ImageFont.truetype('DejaVuSans.ttf',size)
        pen.text(at,string,font=font,fill=color,anchor=anchor)
    num='01' if mode=='clay' else '02'
    source=MASTER if mode=='clay' else RUNTIME
    heading='Clay study' if mode=='clay' else 'Dressed performance'
    draw((48,51),'THRUM     /     M0-D     /     '+num,25,accent,2)
    draw((46,110),'Mara    /    '+heading,56,ink,2)
    draw((w-48,57),'Reopened Blender master' if mode=='clay' else 'Reimported glTF runtime',32,ink,2,'rm')
    draw((w-48,115),source.name+'     /     60 Hz     /     Cycles',25,faint,5,'rm')
    for start,n,y,space in [(0,5,170,12),(5,4,1104,12),(9,3,1866,13)]:
        for i in range(start,start+n):
            name,f,tag,angle,tilt,key,label=VIEWS[mode][i]
            width,height=SIZES[i]
            x=48+(i-start)*(width+space)
            with Image.open(path(mode,i)) as panel:
                assert panel.size==(width,height)
                canvas.paste(panel,(x,y))
            bottom=y+height
            pen.rectangle((x,bottom,x+width-1,bottom+77),fill=tile)
            draw((x+18,bottom+25),label,25,ink,2)
            draw((x+width-18,bottom+25),name+'   '+str(f).zfill(3),22,accent,2,'rm')
            angle=lambda x:(f'{x:+d}°' if x else '0°').replace('-','−')
            draw((x+18,bottom+56),'View  '+angle(VIEWS[mode][i][3])+'     Tilt  '+angle(tilt)+'     Key  '+angle(key),20,faint)
    draw((48,1819),'Moving light',32,ink,2)
    draw((w-48,1819),'Fixed pose and camera     /     Key azimuth relative to camera',24,faint,5,'rm')
    canvas.save(OUT/(mode+'.png'),compress_level=4)
    dump(OUT/(mode+'.json'),dict(source=source.name,sha256=sha(source),renderer='Cycles',views=[
        dict(action=a,frame=f,crop=t,yaw=y,elevation=e,key=k,caption=c)
        for a,f,t,y,e,k,c in VIEWS[mode]]))

if __name__=='__main__':
    mode=sys.argv[1]
    if len(sys.argv)==2:
        plates(mode,range(len(VIEWS[mode])))
        contact(mode)
    elif sys.argv[2]=='compose':contact(mode)
    else:plates(mode,list(map(int,sys.argv[2:])))
