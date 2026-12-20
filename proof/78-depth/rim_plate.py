"""One source mask and the GLB silhouettes with signed chord errors."""
from common import np,HERE,read,sha
from render import Source,Clay,page,label,frame,fit,extract,export,Image,ImageDraw,TEXT,DIM,MINT,SKY,FIRE,GOLD,BG
from compare import check_export
from depth.rays import digest
from depth.chords import height
from flat_lines import continuous,heights,mask
from turnaround.fields import measurement
from isolated import location
from ridge import X,Y


def plate(person='orla',kind='saved',variant='membrane',caption='Rim strain'):
    s=Source(person,kind)
    k='right'
    audit=read(HERE/person/variant/(kind+'-lines.json'))
    parent=audit['parent']
    off='off-checked' if kind=='saved' else 'directOff-checked'
    methods=['source',off,parent,variant]
    m=measurement(s.native,k,s.raw,normals=True)
    view=audit['views'][k]['horizontal']
    step=view['step']
    limit=view['byModel'][parent]['tolerance']
    chosen,counts=mask(m,step,1,limit)
    assert counts['mask']==view['mask'] and chosen[Y,X]
    cam=m.camera
    samples=X+np.arange(-2,3)*step
    title='One crease improves while depth agreement falls'
    im=page(1616,1474,person+'   /   '+kind+' right camera',title,
            'Each column uses the same camera. The five dots mark one horizontal section above the ear. Height is positive towards the camera.')
    labels=['Source','Depth disabled','Ten views',caption]
    top=378,438
    close=378,285
    box=fit(s.shape(k),top)
    crop=frame([X,Y+cam.scale*9],cam.scale*72,close)
    draw=ImageDraw.Draw(im)
    for i,method in enumerate(methods):
        edge=30+392*i
        label(im,(edge,164),labels[i],23,[MINT,DIM,FIRE,GOLD][i],'bold')
        if method=='source':
            picture=s.source(k)
            large=extract(picture,box,top)
            detail=extract(picture,crop,close)
            z=m.z
            low=np.full((*m.z.shape,3),BG,np.uint8)
            low[m.valid]=[63,77,82]
            low[chosen]=MINT
            note=f'{chosen.sum():,} source lines'
        else:
            file=location(person,kind,variant).with_name('checked')/'clay.glb' if method==variant else check_export(person,method)
            assert sha(file)==audit['models'][method]
            mesh=s.fixture.geometry(file)[0]
            clay=Clay(mesh)
            large=clay.draw(cam,box,top)
            detail=clay.draw(cam,crop,close)
            hit,_,z=m.render(*mesh)
            z[hit<0]=np.nan
            line=continuous(hit>=0,step,1)
            h=heights(z,step,1)
            data=view['byModel'][method]
            assert ((abs(h)<=limit)&chosen&line).sum()==data['agreeing']
            low=np.full((*m.z.shape,3),BG,np.uint8)
            low[m.valid]=[42,54,60]
            low[chosen]=[115,161,150]
            low[chosen&(h>limit)]=FIRE
            low[chosen&(h<-limit)]=SKY
            low[chosen&~line]=GOLD
            note=f"{data['within']*100:.2f}% pass    P95 {data['p95']:.2f} mm"
        im.paste(large,(edge,200))
        im.paste(detail,(edge,650))
        xx=edge+close[0]*(samples+.5-crop[0])/crop[2]
        yy=650+close[1]*(Y+.5-crop[1])/crop[3]
        for x in xx:
            draw.ellipse([x-3,yy-3,x+3,yy+3],fill=BG,outline=GOLD,width=2)
        label(im,(edge,949),'Height   '+format(-height(z[Y,samples].astype(float)),'+.2f')+' mm',20,TEXT,'mono')
        im.paste(extract(Image.fromarray(low),crop,close),(edge,1000))
        label(im,(edge,1302),note,21,TEXT,'bold')
    label(im,(30,1350),'Horizontal chord centres in this crop',20,DIM)
    for i,(color,name) in enumerate([(MINT,'Selected'),((115,161,150),'Pass'),(FIRE,'Bulge'),(SKY,'Hollow'),(GOLD,'Missing')]):
        x=428+i*203
        draw.rectangle((x,1350,x+20,1370),fill=color)
        label(im,(x+33,1349),name,20)
    label(im,(30,1407),'Percentages and P95 cover the whole right view. Selection uses source depth and normals alone. A missing pixel fails the entire line.',20,DIM)
    export(im,HERE/person/variant/(kind+'-relief.jpg'))


if __name__=='__main__':
    plate()
