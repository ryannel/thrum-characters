"""Render contact-sheet frames from a clean reload, with a rotating area light."""
import bpy
import numpy as np
from mathutils import Vector
from foundation import SCALE, Z, CACHE, OUT, norm
from asset import PARTS, MASTER, RUNTIME
from master import activate, chair, shader
from score import PERFORM, REPLACE

def vec(p):return Vector(Z[:3,:3]@p)
def aim(obj,target):
    obj.rotation_euler=(target-obj.location).to_track_quat('-Z','Y').to_euler()
def view(theta,h):
    a,e=np.radians([theta,h])
    return np.array([np.sin(a)*np.cos(e),np.sin(e),np.cos(a)*np.cos(e)])

def light(scene,name,watts,color,size):
    lamp=bpy.data.lights.new(name,'AREA')
    lamp.shape='DISK'
    lamp.energy=watts
    lamp.color=color
    lamp.size=size
    obj=bpy.data.objects.new(name,lamp)
    scene.collection.objects.link(obj)
    return obj

def set_stage(scene):
    scene.render.engine='CYCLES'
    scene.cycles.device='CPU'
    scene.cycles.max_bounces=4
    scene.cycles.diffuse_bounces=2
    scene.cycles.glossy_bounces=2
    scene.cycles.transparent_max_bounces=14
    scene.cycles.use_denoising=True
    scene.cycles.use_adaptive_sampling=True
    scene.cycles.adaptive_threshold=.035
    scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGB'
    scene.view_settings.view_transform='AgX'
    scene.view_settings.look='AgX - Medium High Contrast'
    scene.view_settings.exposure=-2.12
    scene.render.use_persistent_data=True
    world=bpy.data.worlds.new('Studio sky')
    world.use_nodes=True
    env=world.node_tree.nodes.get('Background')
    env.inputs['Color'].default_value=(.24,.285,.34,1.)
    env.inputs['Strength'].default_value=.55
    scene.world=world
    # The floor curls up behind each camera. Its geometry never follows the light.
    a=np.linspace(0,np.pi/2,36)
    y=np.r_[-5.,1.4+1.24*np.sin(a),2.64]
    z=np.r_[0.,1.24-1.24*np.cos(a),8.0]-.00015
    v=[(x,u,h) for u,h in zip(y,z) for x in (-7.,7.)]
    q=[(i,i+1,i+3,i+2) for i in range(0,len(v)-2,2)]
    sweep=bpy.data.meshes.new('Studio cove')
    sweep.from_pydata(v,[],q,shade_flat=False)
    ground=bpy.data.objects.new('Cove',sweep)
    scene.collection.objects.link(ground)
    mat=shader('Sweep',dict(color=[.145,.182,.218],rough=.93))
    bs=mat.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Emission Color'].default_value=(.078,.103,.124,1)
    bs.inputs['Emission Strength'].default_value=.68
    sweep.materials.append(mat)
    bpy.ops.object.camera_add()
    camera=bpy.context.object
    scene.camera=camera
    camera.data.type='ORTHO'
    camera.data.clip_start=.01
    camera.data.clip_end=160
    lamps=[light(scene,'Moving key',300,(1.,.876,.744),1.42),
           light(scene,'Book light',118,(.8,.89,1.),2.2),
           light(scene,'Edge',355,(.865,.924,1.),1.16)]
    return camera,lamps

def render(scene,camera,lamps,arm,tag,shot,path,dim,samples):
    f,yaw,pitch,key=shot
    scene.frame_set(f)
    bpy.context.view_layer.update()
    world=arm.matrix_world
    pivot=lambda i:np.array(world@arm.pose.bones[i].head)@Z[:3,:3]
    face=(pivot('left_eye')+pivot('right_eye'))*.5
    hips=pivot('hips')
    if tag=='full':
        foot=.5*(pivot('left_foot')+pivot('right_foot'))
        target=np.array([0.,.843*SCALE,.5*(foot[2]+hips[2])])
        if hips[1]<.7:target[1]=.689*SCALE
        span=2.075
        if f==41:target[0]+=.055
    elif tag in ('portrait','blink','speech','lips'):
        target=face.copy()
        target[2]+=.012 if abs(yaw)<30 else -.061
        target[1]+={'portrait':.003,'blink':.004,'speech':-.025,'lips':-.065}[tag]
        span={'portrait':.331,'blink':.131,'speech':.177,'lips':.097}[tag]
    elif tag=='rim':
        target=pivot('neck')+np.array([.095,-.046,.044])
        span=.329
    elif tag=='eyes':
        target=face.copy();target[1]+=.024;target[2]+=.009
        span=.211
    elif tag=='crown':
        target=face.copy();target[1]+=.04;target[2]-=.078
        span=.318
    elif tag in ('head','bust'):
        target=face.copy()
        target[1]+=.004
        target[2]-=.054
        span=.397 if tag=='head' else .610
        if tag=='bust':target[1]-=.013
    elif tag in ('collar','wire','scapula'):
        target=pivot('neck')*.68+pivot('head')*.32
        span=.459
        if tag=='wire':span=.233
        if tag=='scapula':
            target[1]-=.092
            target[2]-=.038
            span=.555
    else:
        target=hips*.41+face*.59
        target[2]-=.045
        span=1.045
    if tag!='full':span*=SCALE
    cove=bpy.data.objects['Cove']
    cove.location=vec([target[0],0.,target[2]])
    cove.rotation_euler.z=np.radians(yaw)
    camera.location=vec(target+view(yaw,pitch)*4.)
    aim(camera,vec(target))
    camera.data.ortho_scale=span
    for obj,offset,elev,r in zip(lamps,[key,24,-148],[31,6,36],[2.12,2.52,2.10]):
        obj.location=vec(target+r*view(yaw+offset,elev))
        aim(obj,vec(target))
    if len(lamps)>3:
        lamps[3].location=vec(target+1.6*view(yaw-11,13))
        aim(lamps[3],vec(target))
    scene.render.resolution_x,scene.render.resolution_y=dim
    scene.cycles.samples=samples
    scene.render.filepath=str(path)
    bpy.ops.render.render(write_still=True)

