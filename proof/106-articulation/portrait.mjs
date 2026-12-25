import * as T from '/three.module.js';
import {GLTFLoader} from '/loaders/GLTFLoader.js';

const byId=id=>document.getElementById(id);
const {canvas,plot,play,seek,mode,region,light,banner,stamp}=Object.fromEntries(
  ['canvas','plot','play','seek','mode','region','light','banner','stamp'].map(k=>[k,byId(k)]));
const bound=(n,a,b)=>Math.max(a,Math.min(n,b));
const radians=t=>t*Math.PI/180;
const points={face:[0,.04,-.042,.243],mouth:[0,-.006,-.012,.086],eye:[0,.069,-.021,.116]};
const ref=new URL(location.href).searchParams;
const numeric=(name,fallback)=>ref.has(name)&&Number.isFinite(+ref.get(name))?+ref.get(name):fallback;
async function data(url,method){
  const r=await fetch(url);
  if (!r.ok) throw Error(url);
  return r[method]();
}
async function run(){
  const cfg=await data('/review.json','json');
  const end=cfg.actions.length-1, steps=cfg.steps;
  let index=bound(Math.round(numeric('frame',17)*steps),0,end);
  let yaw=bound(numeric('yaw',-23),-93,93),pitch=bound(numeric('pitch',-1),-44,44),zoom=1;
  let mapped=ref.get('map')==='1';
  const fields={};
  let field='error', fieldSelect;
  if(cfg.compare){
    document.querySelectorAll('.overlay strong').forEach((el,i)=>{el.textContent=cfg.compare.labels[i];});
    document.querySelector('.eyebrow').textContent='THRUM  /  SHAPE AND MOTION';
    fieldSelect=document.createElement('select');
    fieldSelect.setAttribute('aria-label','Measurement');
    for(const [name,value] of [['Playback error','error'],['Shape change','form'],['Motion change','motion']]){
      fieldSelect.add(new Option(name,value));
    }
    await Promise.all(['form','motion'].map(async name=>{
      const values=new Uint8Array(await data('/'+name+'.bin','arrayBuffer'));
      if(values.length!==cfg.actions.length*cfg.count)throw Error('Missing '+name+' samples');
      fields[name]={...cfg.compare.fields[name],values};
    }));
    mode.before(fieldSelect);
    mode.textContent='Map';
    if(Object.hasOwn(fields,ref.get('field')))field=ref.get('field');
    fieldSelect.value=field;
    fieldSelect.onchange=()=>{field=fieldSelect.value;mapped=true;show();};
  }
  if(Object.hasOwn(points,ref.get('region')))region.value=ref.get('region');
  seek.max=end;
  const renderer=new T.WebGLRenderer({canvas,antialias:true,preserveDrawingBuffer:true});
  renderer.setPixelRatio(Math.min(1.75,devicePixelRatio));
  renderer.toneMapping=T.ACESFilmicToneMapping;
  renderer.toneMappingExposure=1.03;
  renderer.setClearColor(0x26323d);
  renderer.autoClear=false;
  renderer.shadowMap.enabled=true;
  renderer.shadowMap.type=T.PCFShadowMap;
  const camera=new T.OrthographicCamera(-1,1,1,-1,.1,3);
  const loader=new GLTFLoader();
  const colors=['#838f9f','#24c5bc','#ffb04e','#ed3922'].map(c=>new T.Color(c));
  const table=Array.from({length:256},(_,i)=>{
    const x=Math.min(3,i*3/200), j=Math.min(2,Math.floor(x));
    return colors[j].clone().lerp(colors[j+1],x-j);
  });
  const panels=await Promise.all(cfg.versions.map(async (version,i)=>{
    const [glb,raw]=await Promise.all([loader.loadAsync('/'+i+'.glb'),data('/'+i+'.bin','arrayBuffer')]);
    const errors=new Uint8Array(raw);
    const count=version.count??cfg.count;
    const remap=version.remap?new Uint32Array(await data(version.remap,'arrayBuffer')):null;
    if(remap&&(remap.length!==count||remap.some(id=>id>=cfg.count)))throw Error('Missing material points');
    if(errors.length!==cfg.actions.length*count)throw Error('Missing samples');
    const scene=new T.Scene();
    const mixer=new T.AnimationMixer(glb.scene);
    const action=mixer.clipAction(glb.animations[0]);
    action.setLoop(T.LoopOnce,1);
    action.clampWhenFinished=true;
    action.play();
    const meshes=[];
    glb.scene.traverse(mesh=>{
      if(!mesh.isMesh)return;
      const g=mesh.geometry, ids=g.getAttribute('_site').array;
      if(ids.some(id=>!Number.isInteger(id)||id<0||id>=count))throw Error('Invalid site');
      const attr=new T.BufferAttribute(new Float32Array(ids.length*3),3);
      attr.setUsage(T.DynamicDrawUsage);
      g.setAttribute('color',attr);
      const debug=new T.MeshStandardMaterial({vertexColors:true,roughness:.82});
      mesh.castShadow=mesh.receiveShadow=true;
      mesh.frustumCulled=false;
      meshes.push({mesh,attr,ids,clay:mesh.material,debug});
    });
    const key=new T.DirectionalLight(0xfff0df,2.1);
    key.castShadow=true;
    Object.assign(key.shadow.camera,{left:-.19,right:.19,top:.19,bottom:-.19,near:.2,far:1.75});
    key.shadow.camera.updateProjectionMatrix();
    key.shadow.mapSize.set(1024,1024);
    key.shadow.bias=-.00009;
    key.shadow.normalBias=.0003;
    const edge=new T.DirectionalLight(0xc3e8ff,1.05);
    const sky=new T.HemisphereLight(0xd6e8fe,0x656060,1.20);
    scene.add(glb.scene,key,key.target,sky,edge);
    return {scene,key,edge,sky,mixer,meshes,errors,version,count,remap};
  }));
  function chart(){
    const w=plot.width=plot.clientWidth*2,h=plot.height=plot.clientHeight*2;
    const g=plot.getContext('2d');
    g.fillStyle='#192329';
    g.fillRect(0,0,w,h);
    const series=fields[field]?[{sampled:fields[field].peak}]:cfg.versions;
    const limit=Math.max(.08,...series.flatMap(v=>v.sampled))*1.07;
    for(const [i,v] of series.entries()){
      g.beginPath();
      g.strokeStyle=i||series.length===1?'#7fdfc8':'#ffb981';
      g.lineWidth=1.8;
      for(let j=0;j<=end;j++)g.lineTo(j/end*w,h-2-(h-3)*v.sampled[j]/limit);
      g.stroke();
    }
    g.fillStyle='#ffffeb';
    g.fillRect(Math.floor(index/end*(w-2)),0,2,h);
  }
  function show(){
    const w=canvas.clientWidth,h=canvas.clientHeight,aspect=(w-2)/(2*h);
    if (canvas.width!==Math.floor(w*renderer.getPixelRatio()) || canvas.height!==Math.floor(h*renderer.getPixelRatio()))
      renderer.setSize(w,h,false);
    const [x,y,z,span]=points[region.value];
    const V=span/Math.min(1,aspect*1.1)/zoom, H=V*aspect;
    Object.assign(camera,{left:-H/2,right:H/2,top:V/2,bottom:-V/2});
    const center=new T.Vector3(x,y,z);
    camera.position.setFromSphericalCoords(1,radians(90-pitch),radians(yaw)).add(center);
    camera.lookAt(center);camera.updateProjectionMatrix();
    renderer.setScissorTest(false);
    renderer.clear();
    renderer.setScissorTest(true);
    for(const [i,P] of panels.entries()){
      P.mixer.setTime(index/(steps*cfg.fps));
      P.sky.intensity=mapped?1.9:1.2;
      P.key.target.position.copy(center);
      P.key.position.setFromSphericalCoords(.84,radians(61-pitch*.5),radians(yaw+Number(light.value))).add(center);
      P.edge.position.setFromSphericalCoords(1,radians(67),radians(yaw+140));
      for(const {mesh,attr,ids,debug,clay} of P.meshes){
        if(mapped){
          const values=fields[field]?.values;
          for(let j=0;j<ids.length;j++){
            const id=ids[j];
            const c=table[values?values[index*cfg.count+(P.remap?.[id]??id)]:P.errors[index*P.count+id]];
            attr.setXYZ(j,c.r,c.g,c.b);
          }
          attr.needsUpdate=true;
        }
        mesh.material=mapped?debug:clay;
      }
      const left=i?Math.floor(w/2)+1:0, width=Math.floor(w/2)-1;
      renderer.setViewport(left,0,width,h);
      renderer.setScissor(left,0,width,h);
      renderer.render(P.scene,camera);
      byId('score'+i).value=fields[field]?
        (i?'Peak  '+fields[field].peak[index].toFixed(3)+' mm':'Baseline'):
        P.version.sampled[index].toFixed(4)+' mm';
    }
    byId('legend').hidden=!mapped;
    if(cfg.compare){
      const metric=fields[field];
      byId('legend').lastChild.nodeValue=' '+(metric?metric.limit:.25)+' mm';
      byId('status').textContent=metric?
        'RMS  '+metric.rms[index].toFixed(3)+' mm  ·  Peak site  '+metric.site[index]:
        'Peak error  '+cfg.versions.map(v=>v.scores.three.peak.toFixed(3)+' mm').join(' → ');
      document.querySelector('footer').textContent='Coarse imported GLBs with opaque eyes. '+({
        error:'Each map shows the distance from its own live Blender cage. The graph tracks the maximum error in each import.',
        form:'Both maps show how far each point moved between sculpts in this pose. The graph tracks the largest change.',
        motion:'Both maps compare how far and in what direction each point travelled from its own rest position. The graph tracks the largest difference in this movement.'
      })[field]+(cfg.compare.note??'');
    }
    mode.setAttribute('aria-pressed',String(mapped));
    stamp.value=(index/steps).toFixed(2)+' · '+cfg.actions[index].replace('+',' / ');
    seek.value=index;
    chart();
    canvas.dataset.step=index;
    const u=new URLSearchParams({frame:index/steps,region:region.value,yaw:Math.round(yaw),pitch:Math.round(pitch),map:mapped?1:0});
    if(field!=='error')u.set('field',field);
    if(!playing)history.replaceState(null,'','?'+u);
  }
  let playing=false,start,initial,raf;
  function stop(){
    playing=false;
    cancelAnimationFrame(raf);
    play.textContent='Play';
  }
  function set(k){
    stop();
    index=bound(Math.round(k),0,end);
    show();
  }
  function animate(now){
    if(!playing)return;
    const sample=Math.round(initial+(now-start)*.001*cfg.fps*steps)%(end+steps);
    index=Math.min(sample,end);
    show();
    raf=requestAnimationFrame(animate);
  }
  play.onclick=()=>{
    if(playing){stop();show();return;}
    playing=true;
    play.textContent='Pause';
    start=performance.now();initial=index;
    raf=requestAnimationFrame(animate);
  };
  seek.oninput=()=>set(Number(seek.value));
  light.oninput=show;
  mode.onclick=()=>{mapped=!mapped;show();};
  region.onchange=()=>{zoom=1;show();};
  byId('reset').onclick=()=>{zoom=1;pitch=yaw=0;light.value=-38;region.value='face';mapped=false;field='error';if(fieldSelect)fieldSelect.value=field;show();};
  for(const [name,f,r] of [['Rest',0,'face'],['Smile',17,'mouth'],['Gaze',39,'eye'],['Release',55.5,'mouth'],['Open',64,'mouth'],['Round',74,'mouth'],['Blink',102.5,'eye']]){
    const b=document.createElement('button');
    b.textContent=name;
    b.onclick=()=>{region.value=r;zoom=1;set(f*steps);};
    byId('beats').appendChild(b);
  }
  let drag=null;
  canvas.onpointerdown=e=>{
    drag=[e.clientX,e.clientY,yaw,pitch];canvas.setPointerCapture(e.pointerId);
  };
  canvas.onpointermove=e=>{
    if(!drag)return;
    yaw=bound(drag[2]-(e.clientX-drag[0])*.43,-93,93);
    pitch=bound(drag[3]+(e.clientY-drag[1])*.36,-44,44);
    show();
  };
  canvas.onpointerup=canvas.onlostpointercapture=canvas.onpointercancel=()=>{drag=null;};
  canvas.onwheel=e=>{e.preventDefault();zoom=bound(zoom*Math.exp(-.002*e.deltaY),.72,3.8);show();};
  window.onkeydown=e=>{
    if(e.target.matches('input,select,button'))return;
    if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();set(index+(e.key==='ArrowRight'?1:-1));}
    if(e.key===' '){e.preventDefault();play.click();}
  };
  new ResizeObserver(show).observe(canvas);
  byId('status').textContent='Peak error  '+cfg.versions.map(v=>v.scores.three.peak.toFixed(3)+' mm').join(' → ');
  show();
  play.disabled=false;
  banner.hidden=true;
}
run().catch(e=>{banner.textContent='Playback stopped. '+e.message;console.error(e);});
