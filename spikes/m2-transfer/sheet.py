"""One display pixel per Cycles pixel. Only the reference photo is downsampled."""
from pathlib import Path
import json,os,subprocess,sys
from PIL import Image,ImageDraw,ImageFont
from freeze import src,root,out,sha,freeze

cfg=json.loads((src/'cast_config.json').read_text())
cast=cfg['subjects']
swap='wardrobe_swap'
who=cfg[swap]['subject']
ink='#101a22'
paper='#f2f1e8'
accent='#99e4cc'
soft='#bdd0dc'
sand='#f0bd85'
width=2992

def wide_rise():
    """Give the outstretched hand extra room at the right edge of the chair view."""
    from render import open_runtime,switch,collection,chair,set_stage,light,render,bpy,OUT,RUNTIME
    arm,meshes=open_runtime()
    switch(arm,meshes,'Arrival')
    scene=bpy.context.scene
    chair(collection('Reference chair',scene.collection))
    camera,lamps=set_stage(scene)
    lamps.append(light(scene,'Eye light',24,(1.,.95,.88),.51))
    lamps[0].data.color=(1.,.954,.916)
    lamps[0].data.size=2.45
    for lamp,power in zip(lamps,[485,204,205]):lamp.data.energy=power
    scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value=1.17
    scene.render.threads_mode='FIXED'
    scene.render.threads=4
    path=OUT/'plates/rise_wide.png'
    path.parent.mkdir(exist_ok=True)
    render(scene,camera,lamps,arm,'full',(41,-52,5,-51),path,(376,604),18)
    (OUT/'rise_wide.json').write_text(json.dumps(dict(glb=sha(RUNTIME),sha256=sha(path),frame=41,crop=[56,0,368,604])))
    bpy.ops.wm.read_factory_settings(use_empty=True)

def board(h):
    sheet=Image.new('RGB',(width,h),ink)
    draw=ImageDraw.Draw(sheet)
    def label(x,y,text,size=22,color=soft,bold=False):
        font=ImageFont.truetype('/System/Library/Fonts/Avenir Next.ttc',size,index=2 if bold else 5)
        draw.text((x,y),text,font=font,fill=color,anchor='lm')
    def plate(job,name,x,y):
        path=out/job/'plates'/(name+'.png')
        if name=='rise':
            path=out/job/'plates/rise_wide.png'
            rec=json.loads((out/job/'rise_wide.json').read_text())
            assert rec['glb']==receipts[job]['glb'] and rec['sha256']==sha(path)
            with Image.open(path) as im:sheet.paste(im.crop(rec['crop']),(x,y))
            return
        assert sha(path)==receipts[job]['views'][name]['sha256']
        with Image.open(path) as im:sheet.paste(im,(x,y))
    return sheet,label,plate

def wardrobe():
    panel,label,put=board(724)
    label(32,34,'02    /    WARDROBE TRANSFER',29,accent,True)
    label(640,34,'Arrival 226   ·   Signal 070   ·   Arrival 155',23)
    for x,job,style in [(32,who,'Crew tee  +  tailored trousers'),(1534,swap,'Sleeveless knit  +  cropped trousers')]:
        label(x,82,who.upper()+'     /     '+style,25,paper,True)
        label(x+1130,82,'Original' if job==who else 'From '+cfg[swap]['donor'].title(),22,sand)
        for tag,dx in [('front',0),('back',358),('fit',716)]:put(job,tag,x+dx,108)
    panel.save(out/swap/'swap_comparison.png')
    return panel

def sheets():
    canvas,label,put=board(2560)
    label(32,40,'M2    /    FULL-CHARACTER TRANSFER',36,paper,True)
    label(1090,40,'01    /    DEVELOPMENT CAST',27,accent,True)
    label(2200,40,'GNM BODY V4     /     GLB RELOAD     /     60 Hz',24,soft,True)
    extra,head,view=board(562)
    for i,(job,params) in enumerate(cast.items()):
        x=32+1000*i
        label(x,99,job.upper(),30,sand,True)
        label(x+133,99,f"{params['stature']:.3f} m    /    "+params['hair']['style'].replace('_',' '),22)
        label(x+485,99,'Eye contact     /     Arrival 226',22,paper)
        path=root/'web/public/characters'/job/'front.jpg'
        with Image.open(path) as im:canvas.paste(im.resize((476,476),Image.Resampling.LANCZOS),(x,130))
        put(job,'contact',x+484,130)
        label(x,631,'Blink 211    /    AA and tongue 305',22,paper)
        label(x+484,631,'Smile     /     Arrival 387',22,paper)
        put(job,'blink',x,654)
        put(job,'speech',x,812)
        put(job,'turn',x+484,654)
        for j,(tag,text) in enumerate([('rise','Rise   041'),('stride','Stride   155'),('signal','Signal   066')]):
            label(x+324*j,1159,text,22,paper)
            put(job,tag,x+324*j,1183)
        head(x,38,job.upper()+'     /     AA profile 305',23,sand,True)
        head(x+484,38,'Crown and nape    /    Signal 095',23,paper)
        view(job,'profile',x,70)
        view(job,'rear',x+484,70)
    canvas.paste(wardrobe(),(0,1808))
    canvas.save(out/'m2_full_cast_sheet.png')
    extra.save(out/'profiles_and_crowns.png')
    # Lossless tiles for 1:1 inspection even in viewers with a size cap.
    for i,job in enumerate(cast):
        x=32+1000*i
        canvas.crop((x,68,x+960,1787)).save(out/job/'comparison.png')
        extra.crop((x,0,x+960,562)).save(out/job/'profile_crown.png')
    for x in (0,1496):
        canvas.crop((x,1808,x+1496,2532)).save(out/swap/f'panel_{x//1496}.png')

if __name__=='__main__':
    if sys.argv[1:]==['rise']:
        wide_rise()
        sys.exit(0)
    revision=freeze()
    receipts={}
    for job in [*cast,swap]:
        assert (out/job/'revision.txt').read_text().strip()==revision
        rec=receipts[job]=json.loads((out/job/'renders.json').read_text())
        glb=out/job/(who+'_swapped.glb' if job==swap else job+'_m2.glb')
        assert rec['glb']==sha(glb)
        if job!=swap:
            receipt=out/job/'rise_wide.json'
            if not receipt.exists() or json.loads(receipt.read_text())['glb']!=rec['glb']:
                subprocess.run([sys.executable,'-B',__file__,'rise'],env=dict(os.environ,M2_JOB=job),check=True)
    sheets()
