"""Matched stills. All subjects share cameras, lights, exposure and clip timing."""
from foundation import sha,dump,swap,CONFIG,CID
from studio import *
from master import collection
from readback import open_runtime
from recast import activate as switch

# shot, clip, frame, crop, yaw, elevation, light azimuth, width, height
shots=[
 ('contact',PERFORM,226,'portrait',0,0,-28,476,476),
 ('blink',PERFORM,211,'blink',2,3,36,476,150),
 ('speech',PERFORM,305,'speech',-8,-2,-44,476,318),
 ('turn',PERFORM,387,'portrait',46,7,67,476,476),
 ('rise',PERFORM,41,'full',-52,5,-51,312,604),
 ('stride',PERFORM,155,'full',27,3,33,312,604),
 ('signal',REPLACE,66,'full',-11,4,-35,312,604),
 ('rear',REPLACE,95,'crown',143,24,51,476,476),
 ('profile',PERFORM,305,'portrait',-69,-6,-53,476,476)]
swapshots=[
 ('front',PERFORM,226,'full',0,2,-33,350,616),
 ('back',REPLACE,70,'full',164,4,43,350,616),
 ('fit',PERFORM,155,'torso',-34,6,-45,710,616)]
def produce():
    arm,meshes=open_runtime()
    s=bpy.context.scene
    c=collection('Reference chair',s.collection)
    chair(c)
    camera,lamps=set_stage(s)
    lamps.append(light(s,'Eye light',24,(1.,.95,.88),.51))
    lamps[0].data.color=(1.,.954,.916)
    lamps[0].data.size=2.45
    for lamp,power in zip(lamps,[485,204,205]):lamp.data.energy=power
    s.world.node_tree.nodes['Background'].inputs['Strength'].default_value=1.17
    s.render.threads_mode='FIXED'
    s.render.threads=5
    folder=OUT/'plates'
    folder.mkdir(exist_ok=True)
    records={}
    current=None
    for name,clip,f,tag,yaw,pitch,key,w,h in (([] if swap else shots)+(swapshots if CID==CONFIG['wardrobe_swap']['subject'] else [])):
        if clip!=current:
            switch(arm,meshes,clip)
            current=clip
        c.hide_render=name!='rise'
        path=folder/(name+'.png')
        render(s,camera,lamps,arm,tag,(f,yaw,pitch,key),path,(w,h),20 if w>390 else 14)
        records[name]=dict(clip=clip,frame=f,yaw=yaw,pitch=pitch,key=key,sha256=sha(path))
    dump(OUT/'renders.json',dict(glb=sha(RUNTIME),views=records))
    bpy.ops.wm.read_factory_settings(use_empty=True)
if __name__=='__main__':produce()
