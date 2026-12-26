"""An offline, side-by-side inspection of the original images and text cues."""

import json


def page(evidence, words, *, packed):
    details = {}
    for part, series in evidence.items():
        details[part] = {}
        for angle, items in series.items():
            group = []
            for n, data in items.items():
                pixels = (
                    data["width"]["14"]["waist"]
                    if part == "waist"
                    else data["12"]["shortsRear" if part == "seat" else "chestFront"]
                )
                group.append(dict(path=n + "/" + n if packed else n, pixels=pixels))
            details[part][angle] = group
        details[part]["phrase"] = words[part][0]
    return TEMPLATE.replace(
        "__DATA__", json.dumps(details).replace("<", "\\u003c")
    ).encode()


TEMPLATE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Orla · Proportion controls</title>
<style>
*{box-sizing:border-box}body{max-width:1640px;margin:auto;background:#15191a;color:#ecf0ee;font:15px/1.5 system-ui,sans-serif;padding:19px 24px}
header,nav,footer,figcaption,.links{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
h1{font-size:21px;font-weight:580;margin:0}header,footer,figcaption{justify-content:space-between}
button{color:inherit;background:#262b2c;cursor:pointer;font:inherit;border:1px solid #495053;border-radius:4px;padding:7px 12px}
button[aria-pressed=true]{background:#adead5;color:#10352e;border-color:transparent}
button:hover{border-color:#a2e3cd}nav{margin:12px 0}.gap{flex:auto}
main{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px}
figure{margin:0;min-width:0}figure>div{background:#222829;display:flex;justify-content:center;overflow:hidden}
figure>div>a{display:block;cursor:zoom-in;position:relative;width:min(100%,calc((100vh - 260px) * .6667));aspect-ratio:2/3;min-width:150px;overflow:hidden}
img{width:100%;height:100%;display:block}
.focus img{transform:scale(1.86);transform-origin:50% 34%}
strong{font-weight:550}a{color:#adead5;text-underline-offset:3px}figcaption{margin:6px 0 0}
summary{cursor:pointer}p,footer,small{font-size:13px;color:#bfc9c7}p{margin:5px 0 0}
footer{padding-top:10px;margin-top:12px;border-top:1px solid #394041}small{font-variant-numeric:tabular-nums}
#cue{color:#adead5}#measure{max-width:1040px}#narrative{margin:10px 0}
@media(max-width:850px){main{grid-template-columns:repeat(2,minmax(0,1fr))}body{padding:10px}figure>div>a{width:100%;min-width:0}nav{gap:4px}button{padding:5px 8px}.gap{display:none}}
</style>
<header><h1>Orla <span style="color:#82b5a4">/</span> Proportion controls</h1>
<div class="links"><button id="seat">Seat</button><button id="bust">Bust</button><button id="waist">Waist</button></div></header>
<nav aria-label="View"><button id="diag">45°</button><button id="flat">Profile</button><span class="gap"></span>
<button id="body">Full figure</button><button id="zoom">Torso</button></nav>
<main><figure></figure><figure></figure><figure></figure><figure></figure></main>
<div id="narrative" aria-live="polite"></div><p id="measure"></p>
<footer><span>Vanilla Krea 2 Turbo · seed 707 · 768 × 1152 · 8 steps</span>
<span>Design study · Select an image for its original pixels</span></footer>
<script>
const data=__DATA__,el=id=>document.getElementById(id);
let feature="seat",diag=true,zoom=false;
function on(id,flag){el(id).setAttribute("aria-pressed",String(flag))}
function draw(){
 const waist=feature==="waist", view=diag?"rightquarter":waist?"front":"right";
 const values=data[feature][view],base=values[1].pixels;
 const names=[waist?"Relaxed":"Less","Middle",waist?"Tapered":"More","Words only"];
 for(const id of Object.keys(data))on(id,feature===id);
 el("flat").textContent=waist?"Front":"Profile";
 on("diag",diag);on("flat",!diag);on("body",!zoom);on("zoom",zoom);
 document.querySelector("main").classList.toggle("focus",zoom);
 document.querySelectorAll("figure").forEach((panel,i)=>{
  const d=values[i],change=+(d.pixels-base).toFixed(1),value=+d.pixels.toFixed(1);
  panel.innerHTML='<div><a target="_blank" rel="noopener" href="'+d.path+'.png"><img alt="'+names[i]+' · '+feature+' · '+view+'" src="'+d.path+'.png"></a></div>'+
  '<figcaption><strong>'+names[i]+'</strong><small>'+value+' px'+(i===1?'':' ('+(change>0?'+':'')+change+')')+'</small></figcaption>'+
  '<small><a target="_blank" rel="noopener" href="'+d.path+'.txt">Prompt</a> · <a target="_blank" rel="noopener" href="'+d.path+'.json">Graph</a></small>';
 });
 el("narrative").innerHTML='The first three vary one part of the 3D guide. The last uses the middle guide and adds <span id="cue">“'+data[feature].phrase+'”</span>';
 el("measure").textContent=(waist?"Width through the waist. Smaller means narrower.":feature==="seat"?"Rear edge of the shorts. A lower horizontal coordinate means more rear projection.":"Front edge of the top. A higher horizontal coordinate means more forward projection.")+" Differences are relative to the middle photo. Compare within one camera. Clothing and pose influence the readings.";
}
for(const id of Object.keys(data))el(id).onclick=()=>{feature=id;draw()};
el("diag").onclick=()=>{diag=true;draw()};el("flat").onclick=()=>{diag=false;draw()};
el("body").onclick=()=>{zoom=false;draw()};el("zoom").onclick=()=>{zoom=true;draw()};draw();
</script></html>"""
