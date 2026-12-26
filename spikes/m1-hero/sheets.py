"""Assemble audit plates without filtering or rescaling the runtime renders."""
import json
from lighting import *
ink='#0d171e';mint='#87e4c9';paper='#eff3ee';muted='#a3b8c5';gold='#efb584'
def board(w,h):
    canvas=Image.new('RGB',(w,h),ink)
    draw=ImageDraw.Draw(canvas)
    def label(x,y,msg,scale=20,tint=muted):
        font=ImageFont.truetype('/System/Library/Fonts/Avenir Next.ttc',scale,index=2)
        draw.text((x,y),msg,font=font,fill=tint,anchor='lm')
    return canvas,label
def verify(k,name):
    assert json.loads((CACHE/f'{k}-{name}.json').read_text())['file']==sha(sources[k])
def hero():
    sheet,label=board(2496,2510)
    label(30,46,'MARA     /     ARRIVAL',37,paper)
    label(1775,46,'GNM BODY V4      •      M1     /     60 HZ     /     GLB RELOAD',24,mint)
    for col,name in enumerate(lights):
        verify('M1',name)
        x=24+616*col
        label(x,108,name,30,gold)
        def put(i,x0,y):sheet.paste(Image.open(plate('M1',name,i)),(x+x0,y))
        for i in range(3):put(i,202*i,142)
        for i,s in enumerate(['000    Seated','041    Rise','149    Stride']):label(x+202*i,536,s)
        put(3,0,563)
        label(x,770,'211    Blink')
        put(4,0,798)
        label(x,1402,'226    Eye contact')
        for i,s in enumerate(['248    FF','268    OO','283    MM']):
            put(i+5,i*202,1430)
            label(x+i*202,1605,s)
        put(8,0,1633)
        label(x,2108,'305    AA    /    Jaw and tongue')
        for i,s in enumerate(['387    Smile','420    Release']):
            put(i+9,303*i,2135)
            label(x+303*i,2475,s)
    sheet.save(OUT/'hero_lighting.png')
def compare():
    sheet,label=board(1880,2270)
    label(24,44,'MARA     /     PORTRAIT AND PERFORMANCE',32,paper)
    label(1502,44,'ARRIVAL     •     OVERCAST',24,mint)
    ref=Image.open(reference).convert('RGB')
    label(24,103,'01     /     front.jpg',26,gold)
    sheet.paste(ref.resize((600,600),Image.Resampling.LANCZOS),(24,133))
    label(24,759,'Portrait    /    Neutral')
    sheet.paste(ref.crop((148,267,748,484)),(24,785))
    label(24,1028,'Eyes    /    Native pixels')
    sheet.paste(ref.crop((148,484,748,701)),(24,1054))
    label(24,1297,'Lip line    /    Native pixels')
    sheet.paste(ref.crop((148,270,748,708)),(24,1323))
    label(24,1787,'Reference    /    Resting mouth and eye spacing')
    for i in range(3):sheet.paste(Image.open(plate('M1','overcast',i)),(24+202*i,1822))
    label(24,2222,'M1    /    Seated, rise and stride')
    for col,k in enumerate(['M0D','M1']):
        verify(k,'pair')
        x=640+616*col
        label(x,103,['02     /     M0-D','03     /     M1 Hero'][col],26,[muted,mint][col])
        for i,(y,s) in enumerate([(133,'420    Release'),(785,'226    Contact'),(1054,'211    Blink cue'),(1323,'305    Open vowel'),(1813,'149    Knit armhole')]):
            im=Image.open(plate(k,'pair',i))
            sheet.paste(im,(x,y))
            label(x,y+im.height+24,s)
    sheet.save(OUT/'compare_m0d_vs_m1.png')
if __name__=='__main__':
    hero();compare()
    dump(OUT/'plates.json',dict(sha256={p.name:sha(p) for p in [reference,*sources.values(),OUT/'hero_lighting.png',OUT/'compare_m0d_vs_m1.png']},lights=lights,arrival=arrival,comparison=comparison))
