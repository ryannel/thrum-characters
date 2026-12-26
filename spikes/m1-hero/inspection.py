"""Supplemental close inspection on clay and a GLB gaze, blink and smile sequence."""
from lighting import *
from readback import open_runtime
def strip():
    out=Image.new('RGB',(1600,1220),'#0d171e')
    bpy.ops.wm.open_mainfile(filepath=str(MASTER),load_ui=False,use_scripts=False)
    activate('Arrival')
    arm=bpy.data.objects['Deform']
    clay=shader('Marble',dict(color=[.46,.42,.38],rough=.6))
    for k in PARTS:
        o=bpy.data.objects[k]
        if k in ['Brows','Hair','Lashes','CorneaLeft','CorneaRight']:o.hide_render=True
        else:o.data.materials[0]=clay
    s=bpy.context.scene
    cam,lamps=set_stage(s)
    for i,(angle,key) in enumerate([(0,-70),(0,70),(-38,65),(78,-58)]):
        p=CACHE/f'sculpt{i}.png'
        render(s,cam,lamps,arm,'portrait',(226,angle,-3,key),p,(400,400),12)
        out.paste(Image.open(p),(i*400,0))
    arm,objs=open_runtime()
    s=bpy.context.scene
    cam,lamps=set_stage(s)
    switch(arm,objs,'Arrival')
    for i,f in enumerate([185,202,209,211,214,220,257,286]):
        p=CACHE/f'look{i}.png'
        render(s,cam,lamps,arm,'blink',(f,0,0,-36+i*10),p,(400,180),14)
        out.paste(Image.open(p),(i%4*400,410+(i//4)*185))
    switch(arm,objs,'Signal')
    for i,(f,tag,yaw) in enumerate([(26,'head',128),(61,'portrait',-64),(90,'full',17),(120,'portrait',3)]):
        p=CACHE/f'signal{i}.png'
        render(s,cam,lamps,arm,tag,(f,yaw,5,50),p,(400,432),14)
        out.paste(Image.open(p),(i*400,788))
    out.save(OUT/'inspection.png')
    bpy.ops.wm.read_factory_settings(use_empty=True)
if __name__=='__main__':strip()
