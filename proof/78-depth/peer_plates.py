"""Visualise native parallax support, with no interpolation in the tests."""
from render import Source,BG,MINT,TEXT,DIM,GOLD,Image,ImageDraw,page,label,fit,extract,export
from common import HERE,read,np
from native_peers import policy,codes
from report import pct
import sys

PALETTE = ((106,127,148),MINT,(237,109,91),GOLD)


def draw(name,kind):
    src = Source(name,kind)
    report = read(HERE/name/(kind+'-peers.json'))
    assert report['settings']==policy(name,kind)
    w,h = size = (368,406)
    width = 72+5*w+4*10
    im = page(width,2*(h+92)+247,name+'    /    '+('Saved plate' if kind=='saved' else 'Replacement plate'),
              'Where the maps agree',
              'Each pixel is tested against the other registered views. All four neighbouring depth samples must agree for a match. Percentages count support without conflict.')
    for i,(tag,c) in enumerate(zip(['Undecided','Support only','Conflict only','Both'],PALETTE,strict=True)):
        x = 36+i*310
        ImageDraw.Draw(im).rounded_rectangle((x,160,x+24,184),radius=6,fill=c)
        label(im,(x+36,160),tag,21,TEXT,'bold')
    lut = np.tile(np.array(BG,dtype='uint8'),(256,1))
    lut[:4] = PALETTE
    for i,key in enumerate(src.ring):
        x,y = 36+i%5*(w+10),252+i//5*(h+90)
        label(im,(x+w/2,y-35),'Front' if not i else src.view_title(key),21,TEXT,'bold','ma')
        data = codes(name,kind,key,report)
        img = Image.fromarray(lut[data])
        im.paste(extract(img,fit(img.size,size),size),(x,y))
        r = report['views'][key]
        label(im,(x+w/2,y+h+5),pct(r['groups']['supported']/r['valid'])+'%  ·  '+
              f"{r['groups']['supported']:,} px",20,MINT,'bold','ma')
    label(im,(36,im.height-35),'A conflict concerns a fixed calibration. A point behind another surface can be occluded. Unobserved and missing pixels stay outside this colour key.',19,DIM)
    export(im,HERE/name/(kind+'-peers.jpg'))


if __name__=='__main__':
    for job in sys.argv[1:]:
        draw(*job.split('/'))
