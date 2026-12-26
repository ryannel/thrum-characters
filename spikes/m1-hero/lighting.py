"""Matched Cycles renders. Each plate comes from a 60 Hz GLB import."""
from foundation import ROOT,BASELINE,sha,dump,sys
from studio import *
from recast import activate as switch
from master import collection
from PIL import Image,ImageDraw,ImageFont
sources={'M0D':BASELINE/'mara_gnm.glb','M1':RUNTIME}
reference=ROOT/'web/public/characters/mara/front.jpg'
lights={
'midday_sun':(-32,480,.31,(1.,.945,.862),151,246,.95),
'overcast':(-25,475,3.1,(.93,.96,1.),202,205,1.25),
'raking':(79,448,.96,(1.,.90,.79),134,285,.58),
'dim_warm':(-51,275,1.16,(1.,.61,.39),72,131,.25)}
# frame, shot, azimuth, elevation, pixel width and height
arrival=[(0,'full',57,6,196,370),(41,'full',-49,6,196,370),(149,'full',20,4,196,370),
         (211,'blink',2,3,600,183),(226,'portrait',0,0,600,580),
         (248,'lips',-7,-3,196,151),(268,'lips',12,0,196,151),(283,'lips',-4,2,196,151),
         (305,'speech',-5,0,600,452),(387,'portrait',-15,4,297,315),(420,'portrait',17,2,297,315)]
comparison=[(420,'portrait',0,0,600,600),(226,'blink',0,0,600,217),(211,'blink',0,0,600,217),
            (305,'speech',-5,0,600,438),(149,'rim',53,8,600,405)]
def plate(k,light_id,i,compare=False):
    return CACHE/f"{k}-{'pair' if compare else light_id}-{i:02}.png"
def produce(k,subset):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s=bpy.context.scene
    s.render.fps=60;s.render.fps_base=1.
    s.frame_start=0;s.frame_end=420
    bpy.ops.import_scene.gltf(filepath=str(sources[k]),disable_bone_shape=True,bone_heuristic='BLENDER')
    arm,=[o for o in bpy.data.objects if o.type=='ARMATURE']
    meshes={o.data.name:o for o in bpy.data.objects if o.type=='MESH'}
    switch(arm,meshes,'Arrival')
    c=collection('Reference chair',s.collection)
    chair(c)
    camera,lamps=set_stage(s)
    lamps.append(light(s,'Eye light',22,(1.,.95,.88),.51))
    s.render.threads_mode='FIXED';s.render.threads=8
    for name in subset:
        pair=name=='pair'
        key,energy,width,color,fill,edge,sky=lights['overcast' if pair else name]
        lamps[0].data.color=color
        lamps[0].data.size=width
        for lamp,power in zip(lamps,[energy,fill,edge,10 if name=='dim_warm' else 24]):lamp.data.energy=power
        s.world.node_tree.nodes['Background'].inputs['Strength'].default_value=sky
        for i,(f,tag,yaw,pitch,w,h) in enumerate(comparison if pair else arrival):
            c.hide_render=f>50
            path=plate(k,name,i,pair)
            render(s,camera,lamps,arm,tag,(f,yaw,pitch,key),path,(w,h),28 if w>390 else 16)
        dump(CACHE/f'{k}-{name}.json',dict(file=sha(sources[k])))
    bpy.ops.wm.read_factory_settings(use_empty=True)
if __name__=='__main__':produce(sys.argv[1],sys.argv[2:])
