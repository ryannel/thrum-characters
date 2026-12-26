"""Reimport both GLBs. Same lens, camera offsets, key, time and render settings per pair."""
import bpy
import sys
from foundation import ARCH,CACHE,OUT,sha,dump
from asset import RUNTIME
from recast import activate
from studio import set_stage,render
from PIL import Image,ImageDraw,ImageFont
sources={'C':ARCH/'mara_m0c.glb','D':RUNTIME}
views=[('Arrival',279,'eyes',-14,4,50,(864,490)),
       ('Signal',43,'crown',137,27,-59,(864,640)),
       ('Arrival',146,'full',31,13,57,(426,660)),
       ('Signal',93,'full',-19,9,-45,(426,660))]
def pair(k):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s=bpy.context.scene
    s.render.fps=60;s.render.fps_base=1.
    s.frame_start=0;s.frame_end=420
    bpy.ops.import_scene.gltf(filepath=str(sources[k]),disable_bone_shape=True,bone_heuristic='BLENDER')
    arm,=[o for o in bpy.data.objects if o.type=='ARMATURE']
    meshes={o.data.name:o for o in bpy.data.objects if o.type=='MESH'}
    if k=='C':
        class Origin:
            matrix_world=arm.matrix_world
            class pose:
                bones={n:arm.pose.bones[name] for n,name in zip(('hips','left_foot','right_foot','left_eye','right_eye'),('Hips','LeftFoot','RightFoot','Gaze.L','Gaze.R'))}
        pivot=Origin()
    else:pivot=arm
    camera,lamps=set_stage(s)
    s.render.threads_mode='FIXED';s.render.threads=8
    for i,(name,f,tag,angle,tilt,key,size) in enumerate(views):
        activate(arm,meshes,name)
        render(s,camera,lamps,pivot,tag,(f,angle,tilt,key),CACHE/f'pair{k}{i}.png',size,32 if i==0 else 20)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    dump(CACHE/f'pair{k}.json',{'sha256':sha(sources[k])})
def join():
    import json
    pic=Image.new('RGB',(1808,2060),'#10181f')
    pen=ImageDraw.Draw(pic)
    def label(x,y,t,col='#d7e3e7',size=23):
        pen.text((x,y),t,fill=col,font=ImageFont.truetype('/System/Library/Fonts/Avenir Next.ttc',size,index=2),anchor='lm')
    for k,x in [('C',32),('D',912)]:
        assert json.loads((CACHE/f'pair{k}.json').read_text())['sha256']==sha(sources[k])
        label(x,48,'M0-C    /    ICT Light + SOMA-X' if k=='C' else 'M0-D    /    GNM Body v4','#e3ad83' if k=='C' else '#7cdcca',33)
        for i,(dx,y) in enumerate([(0,90),(0,635),(0,1330),(438,1330)]):
            im=Image.open(CACHE/f'pair{k}{i}.png')
            pic.paste(im,(x+dx,y))
            name,f,tag,*_=views[i]
            label(x+dx,y+im.height+26,['Brow and lash line','Crown and nape','Stride','Arm cue'][i]+'   /   '+name+' '+str(f))
    pic.save(OUT/'compare_vs_m0c.png')
    dump(OUT/'compare_vs_m0c.json',dict(inputs={k:sha(p) for k,p in sources.items()},views=views))
if __name__=='__main__':
    for k in sys.argv[1:] or ['C','D','join']:
        if k=='join':join()
        else:pair(k)
