from sheets import *
bpy.ops.wm.open_mainfile(filepath=str(MASTER),load_ui=False,use_scripts=False)
arm=bpy.data.objects['Deform']
scene=bpy.context.scene
camera,lamps=set_stage(scene)
for i in [6,5,4,10]:
    name,f,tag,angle,tilt,key,label=VIEWS['dressed'][i]
    activate(name)
    bpy.data.collections['Set · authoring only'].hide_render=True
    render(scene,camera,lamps,arm,tag,(f,angle,tilt,key),CACHE/f'preview{i}.png',SIZES[i],12)
bpy.ops.wm.read_factory_settings(use_empty=True)
