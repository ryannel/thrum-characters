"""Small display wells for close street-level views. No full interior is required."""

from math import cos,sin,tau
from random import Random

COLOURS=("Claret","Gold","Pine","Marine","Cream","Velvet","Sage","Ochre","Navy")


def flowerpot(s,x,y,z,height,seed):
    rng=Random(seed)
    s.select("Plants")
    r=min(.134,height*.27)
    top=z+.356*height
    s.turned(rng.choice(("Terracotta","Tile","Sage")),x,y,[(z,.724*r),(top-.023,r),(top,1.03*r)],9)
    s.rod("Shadow",(x,y,top),(x,y,top+.004),r*.92,9)
    for i in range(13):
        a=tau*(i+rng.random())/13
        length=r*rng.uniform(.31,1.372)
        high=z+height*rng.uniform(.58,1)
        tip=(x+length*cos(a),y+length*sin(a),high)
        u,v=(-.046*sin(a),.046*cos(a))
        mid=x+length*.58*cos(a),y+length*.58*sin(a)
        stem=(x,y,top-.004)
        left=(mid[0]+u,mid[1]+v,(high+top)*.5)
        right=(mid[0]-u,mid[1]-v,(high+top)*.5)
        peak=(mid[0],mid[1],(high+top)*.5+.026)
        faces=[(0,1,2),(1,3,2),(2,3,4),(2,4,0)]
        s.mesh(rng.choice(("Forest","Leaf","Plants")),[stem,left,peak,tip,right],
               faces)
        if i%3==0:
            s.oval(rng.choice(("Oxblood","Cream","Velvet")), *tip,.037,.036,.036,6)


def display(s,box):
    p=s.plan
    rng=Random(87*p.index+len(p.lot["label"]))
    x,z,w,h=box
    a,b=x-w*.5,x+w*.5
    rear=1.376
    s.select("ShopInterior")
    s.block("SmokedOak",a-.186,b+.186,rear,rear+.062,z-.38,z+h+.186)
    s.block("Oak",a-.099,b+.099,-.277,rear,z-.032,z+.01)
    s.block("Linen",a-.099,b+.099,-.18,rear,z+h,z+h+.064)
    for u in (a-.081,b+.081):
        s.block("DarkOak",u-.059,u+.059,-.22,rear,z-.162,z+h)
    trade=p.shop_name
    # Back shelving and lower plinths, with a clear band below the hanging lamp.
    for j in range(3):
        length=w*(.83 if j==0 else .7)
        low=z+.12+.43*j
        y=.135 if j==0 else .846
        s.select("Cabinet",.004)
        s.box("Oak",x,y,low-.028,length+.117,.39,.056)
        s.box("Brass",x,y-.2,low-.023,length+.088,.012,.021)
        if j==0:s.box("DarkOak",x,y,low-.079,length,.365,.096)
        else:
            for sign in (-1,1):
                s.box("Oak",x+sign*length*.5,y,low-.208,.033,.365,.419)
        s.select("Stock",.001)
        if trade=="Books":
            for k in range(18):
                u=x+length*((k+.5)/18-.5)
                height=rng.uniform(.19,.349)
                t=length/18-.006
                s.box(rng.choice(COLOURS),u,y,low+height*.5,t,.178,height)
                for f in (.182,.761):
                    s.box("Gold",u,y-.091,low+f*height,t-.009,.005,.009)
        elif trade=="Fabric":
            for k in range(9):
                u=x+length*((k+.5)/9-.5)
                for m in range(4):
                    s.box(rng.choice(COLOURS),u,y,low+.031+m*.061,length/9-.026,.242,.062)
                s.box("Cream",u,y-.122,low+.121,.032,.006,.241)
        elif trade=="Maps":
            for k in range(3):
                u=x+length*(k-1)/3
                edge=min(.35,length*.30)
                s.box("Gold",u,y,low+.185,edge,.035,.37)
                s.box("Linen",u,y-.021,low+.185,edge-.022,.009,.348)
                s.box("Marine",u,y-.027,low+.191,edge-.069,.006,.258)
                for m in range(3):
                    s.rod("Mint" if m>0 else "Ochre",(u+(.067*(m-1)),y-.032,low+.183+.026*m),
                          (u+(.067*(m-1)),y-.036,low+.183+.026*m),.041+.015*m,7)
        elif trade=="Florist":
            for k in range(4):
                flowerpot(s,x+length*((k+.5)/4-.5),y,low,.49 if j==0 else .356,p.index+k+4*j)
        elif trade=="Tea":
            for k in range(8):
                u=x+length*((k+.5)/8-.5)
                r=min(length/20,.082)
                s.turned(rng.choice(COLOURS),u,y,[(low,r),(low+.239,r)],10)
                s.turned("Gold",u,y,[(low+.236,r*1.03),(low+.26,r*1.03)],10)
                s.box("Linen",u,y-r,low+.108,r*1.05,.011,.094)
        elif trade=="Cafe":
            for k in range(4):
                u=x+length*((k+.5)/4-.5)
                s.turned("Tile",u,y,[(low,.088),(low+.03,.152)],10)
                s.turned("Madeira",u,y,[(low+.03,.125),(low+.171,.12)],12)
                s.turned("Ivory",u,y,[(low+.156,.124),(low+.184,.124)],12)
                for m in range(3):
                    t=m*tau/3
                    s.oval("Velvet",u+.071*cos(t),y+.071*sin(t),low+.192,.023,.021,.022,5)
        elif trade=="Wine":
            for k in range(10):
                u=x+length*((k+.5)/10-.5)
                s.turned("Bottle" if k%4 else "Oxblood",u,y,[(low,.044),(low+.24,.044),(low+.267,.02),(low+.353,.017)],7)
                s.turned("Ivory",u,y,[(low+.058,.045),(low+.146,.045)],7)
                s.turned("Gold",u,y,[(low+.337,.021),(low+.358,.021)],7)
        else:
            for k in range(5):
                u=x+length*((k+.5)/5-.5)
                tall=rng.uniform(.139,.301)
                s.turned(rng.choice(("Terracotta","Mint","Tile","Sage")),u,y,[(low,.063),(low+tall*.32,.103),(low+tall*.65,.109),(low+tall*.93,.039),(low+tall,.047)],9)
    for u in (x-w*.25,x+w*.25):
        s.select("Pendants")
        t=z+h-.42
        s.rod("Brass",(u,.439,t),(u,.439,z+h),.009,6)
        s.turned("Brass",u,.439,[(t-.105,.156),(t-.088,.156),(t,.037),(t+.038,.028)],12)
        s.turned("Light",u,.439,[(t-.156,.023),(t-.107,.073)],9)
        s.light(u,.29,t-.188,48,.193)
