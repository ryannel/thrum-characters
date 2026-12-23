// A work session always points to one published report. The experiment
// catalogue, its insertion order and newer reruns cannot change an old link.
import {lockStep} from '../82-references/state.js'
import {clamp,readView,serialize} from './state.js'

export const digest=value=>typeof value==='string'&&/^[a-f0-9]{64}$/.test(value)
export const pages=['inputs','sculpt','checks']
export const pageLabel={inputs:'References',sculpt:'Sculpt',checks:'Checks'}
const choice=(p,key,values,initial)=>{
  const v=p.get(key)??initial
  if(!values.includes(v))throw Error('Invalid '+key+' in review link')
  return v
}
const whole=(p,key,limit,fallback)=>{
  const v=Number(p.get(key)??fallback)
  if(!Number.isInteger(v)||v<1||v>limit)throw Error('No such '+key+' in this sequence')
  return v
}
export function workflow(report,run='ten'){
  if(report.front)return frontWorkflow(report,run)
  const group=report.locks
  const path=group?.cases?.[run]
  if(!path?.scores?.length||!digest(report.studies?.orbitSelected))throw Error('Missing published steps')
  const count=path.scores.length
  const stages=path.scores.map((entry,i)=>{
    const step=lockStep(group,run,i+1)
    if(!digest(entry.build)||!path.trial.order[i]||!entry.view||
       !Number.isInteger(entry.triangles)||entry.triangles<=0||
       i>0&&entry.triangles<path.scores[i-1].triangles)
      throw Error('Invalid step record')
    return {...step,index:i+1,name:entry.view,job:path.trial.order[i],build:entry.build,
      parent:i?step.earlier.build:null,previous:i?step.earlier.triangles:0}
  })
  for(const field of ['name','build','job']){
    if(new Set(stages.map(r=>r[field])).size!==count)throw Error('Duplicate '+field+' in step list')
  }
  return {count,stages,run,subject:report.subject,native:report.studies.orbitSelected,
    checks:report.studies.orbitAudit}
}

// These are alternatives at one registered camera. Never pass them to
// lockStep, which describes a sequence ending on a closed surface.
function frontWorkflow(report,run){
  const {front,studies}=report
  const {order,choice,archive,methods}=front
  if(report.schema!==1||!digest(archive)||!digest(studies?.orbitSelected)||
     !Array.isArray(order)||!order.includes('previous')||!order.includes(choice)||
     !order.includes(run)||new Set(order).size!==order.length||
     order.length!==Object.keys(methods).length)throw Error('Missing front comparison')
  for(const name of order){
    const r=methods[name]
    if(!/^[a-z][a-z0-9-]*$/.test(name)||!Object.hasOwn(methods,name)||
       !digest(r.build)||!digest(r.quality)||!Number.isInteger(r.triangles)||r.triangles<1||
       !(r.outline>=0&&r.outline<=1)||!Number.isInteger(r.valid)||r.valid<1||
       r.valid!==methods.previous.valid||['normal','depth'].some(k=>r[k]?.length!==3||
       r[k].some((n,i)=>!Number.isInteger(n)||n<0||n>r.valid||i&&r[k][i-1]>n)))
      throw Error('Invalid front measurement')
  }
  const wider=front.wider??front.consistency
  if(wider){
    if(front.consistency&&front.wider||Object.keys(wider).length!==order.length||
       !digest(front.wider?front.samples:front.sampling)||
       front.wider&&(!digest(studies.orbitSelectedDetail)||!front.sensors))
      throw Error('Missing front controls')
    for(const k of order){
      const control=wider[k],method=methods[k]
      if(control?.build!==method.build||!control.mesh?.match(/^[0-9a-f]{64}\.glb$/)||
         front.consistency&&(!Number.isFinite(control.relief?.centre?.median)||!Number.isFinite(control.lid)))
        throw Error('Mismatched front controls')
      const regions=front.wider?['head','hand0','hand1','foot0','foot1']:['head','hand0','hand1']
      for(const region of regions){
        const row=control.regions?.[region]
        if(!row||!Number.isSafeInteger(row.count)||row.count<1||
           row.count!==wider.previous?.regions?.[region]?.count||
           front.wider&&row.tilt!==wider.previous?.regions?.[region]?.tilt||
           !Number.isSafeInteger(row.missing)||row.missing<0||row.missing>row.count||
           [row.raw,row.aligned].some(n=>!Number.isSafeInteger(n)||n<0||n>row.count-row.missing)||
           [row.median,row.tilt].some(n=>!(n>=0&&n<=180&&Number.isFinite(n)))||
           !Number.isFinite(row.cosine)||Math.abs(row.cosine)>1)
          throw Error('Invalid wider window comparison')
      }
    }
  }
  if(front.sensors){
    checkSensors(front.sensors)
    const ref=front.sensors.residual
    if(ref&&(!order.includes(ref.method)||methods[ref.method].build!==ref.build))
      throw Error('Different mesh in sampling control')
  }
  if(front.optics)checkOptics(front)
  if(front.relief)checkRelief(front)
  if(front.edges)checkEdges(front)
  if(front.balance)checkBalance(front)
  if(front.tracks)checkTracks(front)
  if(front.pairs){
    const p=front.pairs,h=p.held?.all
    const count=x=>Number.isSafeInteger(x)&&x>=0
    if(!front.balance||!digest(p.report)||!count(h?.count)||!h.count||
        ![h.pairs?.within1,h.single?.within1].every(x=>count(x)&&x<=h.count)||
        JSON.stringify(p.grid)!==JSON.stringify(front.edges.grid)||!!p.steep===!!p.folds)
      throw Error('Missing repeated depth checks')
    if(p.folds)checkFolds(front,count)
    else for(const k of ['eyes','mouth','hand0','hand1']){
      const r=p.steep?.[k]
      if(!methods.midpoints||!methods.bends||!count(r?.n)||!r.n||['midpoints','bends'].some(id=>{
        const deg=r.methods?.[id]?.aligned
        return !Number.isFinite(deg)||deg<0||deg>180
      }))throw Error('Missing turn comparison')
    }
  }
  if(front.overlap)checkOverlap(front)
  if(front.jaw)checkJaw(front)
  const job=front.job??'blend48'
  if(typeof job!=='string'||!/^[a-z][a-z0-9_]{0,40}$/.test(job))throw Error('Missing front job')
  const stage=name=>{
    const t=methods[name]
    return {index:1,name:'Front',job,build:t.build,parent:null,previous:0,method:name,
      here:{triangles:t.triangles,components:1,incoming:[t.outline,t.depth[2]/t.valid,t.normal[2]/t.valid]}}
  }
  return {count:1,stages:[stage(run)],run,subject:report.subject,native:studies.orbitSelected,
    front,baseline:stage('previous')}
}

function checkOverlap({overlap:data,methods,choice}){
  const count=n=>Number.isSafeInteger(n)&&n>=0
  if(choice!=='protect'||!data.protect||!data.separate?.added)throw Error('Missing arm control')
  for(const name of ['protect','continuous','separate']){
    const entry=data[name]
    if(!methods[name]||!count(entry?.added)||!count(entry.moved)||entry.nativeChanges!==0||
       !!entry.added!==(name==='separate')||!!entry.moved!==(name!=='protect'))
      throw Error('Changed arm outline or source')
    for(const side of ['left','right']){
      const r=entry[side],ref=data.protect[side]
      if(!count(r?.count)||!r.count||!count(r.rows)||!count(r.paired)||r.paired>r.rows||
         r.paired<.75*r.rows||r.rows!==ref?.rows||r.count!==ref?.count||!count(r.both)||
         ![r.original,r.repeat,r.source,r.crop].every(q=>q&&count(q.within)&&q.within<=r.count&&
           Number.isFinite(q.median)&&q.median>=0&&Number.isFinite(q.p95)&&q.p95>=q.median)||
         r.both>Math.min(r.original.within,r.source.within))throw Error('Invalid arm observations')
      if(name==='separate'){
        const gap=entry.solve?.[side]?.gapMm
        if(gap?.length!==3||!gap.every((v,i)=>Number.isFinite(v)&&v>0&&(!i||v>=gap[i-1])))
          throw Error('Reversed arm overlap')
      }
    }
  }
}

function checkFolds(front,count){
  const {pairs:p,order,choice,sensors:{size:[w,h]}}=front
  const base=p.geometry?.follow
  const valid=a=>Array.isArray(a)&&a.length===4&&a.every(Number.isFinite)
  const diagonal=!!p.fans?.corner?.diagonal
  const blend=!!p.fans?.tangent?.blend
  const rim=!!p.fans?.tangent?.rim,arms=!!p.fans?.tangent?.underarms
  const outline=!!p.fans?.web?.outline,arcs=!!p.fans?.perimeter?.arcs
  const patches=!!p.fans?.arcs?.patch,openings=!!p.fans?.headrange?.opening
  const crown=!!p.fans?.opening?.scalp,shift=!!p.fans?.scalp?.shift
  let additions=[],selected='split'
  if(blend){
    additions=['cycle','corner','linear','tangent']
    const neck=!!p.fans?.protect?.neck
    const chin=!!p.fans?.adaptive?.chin
    const broad=!!p.fans?.inset?.broad
    const fingers=!!p.fans?.shared?.fingers
    if([rim,arms,neck,chin,broad,fingers,outline,arcs,patches,openings,crown,shift].filter(Boolean).length>1)throw Error('Ambiguous front comparison')
    if(shift)additions.push(...checkShift(front,count))
    if(openings||crown)additions.push(...checkContour(p,count,crown))
    if(patches){
      checkPatches(p,count)
      additions.push('arcs','heights','frameguard','windows','headrange')
    }
    if(arcs){
      checkArcs(p,count)
      additions.push('perimeter','capped','shortarc','twoway','arcs')
    }
    if(outline){
      checkOutline(p,count)
      additions.push('web','border','direct','resist','perimeter')
    }
    if(fingers){
      checkFingers(p,count)
      additions.push('shared','anchored','excess','force','web')
    }
    if(broad){
      checkBroad(p,count)
      additions.push('inset','shorter','longer','room','broad')
      if(p.fans.guarded)additions.push('guarded','shared')
    }
    if(chin){
      checkChin(p,count)
      additions.push('adaptive','divided','unsplit','chin')
      if(p.fans.inset)additions.push('inset')
    }
    if(neck){
      checkNeck(p,count)
      additions.push('protect','loose','firm','neck')
      if(p.fans.adaptive)additions.push('adaptive')
    }
    if(rim){
      checkRim(p,count)
      additions.push('chord','radial')
    }
    if(arms){
      checkUnderarms(p,count)
      additions.push('shared','planes','grazing','protect')
    }
  }else if(diagonal)additions=['cycle','length','corner']
  else if(p.fans)additions=['lines','corners','average','cycle']
  else if(p.changes)additions=['facing','lines']
  if(additions.length)selected=additions.at(-1)
  const controls=p.fans?['follow']:['follow','fixed','local','split']
  if(choice!==selected||p.nativePixels!==w*h||!count(base?.boundaryVertices)||!base.boundaryVertices||
     !count(base.vertices)||base.vertices<=base.boundaryVertices||p.probes?.length!==4||
     !p.probes.every(a=>valid(a)&&a[0]>=0&&a[0]<a[1]&&a[1]<=w&&a[2]>=0&&a[2]<h))
    throw Error('Missing fold locations')
  for(const name of [...controls,...additions]){
    const v=p.geometry[name]
    const moved=outline&&['border','direct','resist','perimeter'].includes(name)?p.fans[name].outline.edge:
      arcs&&['perimeter','capped','shortarc','twoway','arcs'].includes(name)?p.fans.perimeter.arcs.inherited:
      shift&&['localbend','bends'].includes(name)?p.geometry.banks?.moved:
      shift&&['looseseams','seams','longsides','sides'].includes(name)?p.geometry.bends.moved+p.fans[name].shift.rimChange:
      shift&&p.fans[name]?.shift?p.fans.scalp.shift.inherited+(p.fans[name].shift.rimChange||0):
      crown&&p.fans[name]?.scalp?p.fans.opening.scalp.inherited+p.fans[name].scalp.edge:
      openings&&p.fans[name]?.opening?p.fans.headrange.opening.inherited+p.fans[name].opening.edge:
      patches&&p.fans[name]?.patch?p.fans.arcs.patch.inherited:0
    if(!order.includes(name)||v?.moved!==moved||v.nativeChanges!==0||!count(v.added)||
       v.boundaryVertices!==base.boundaryVertices||v.vertices!==base.vertices+v.added||
       (v.added>0)!==(name==='split'||additions.includes(name))||!(Number.isFinite(v.minimumJawMm)&&v.minimumJawMm>0))
      throw Error('Changed open boundary')
  }
  for(const name of ['whole','tight','wide','aligned',...order]){
    if(!['short','long','nearby'].every(k=>valid(p.folds[name]?.[k])))
      throw Error('Missing fold comparison')
  }
  if(diagonal){
    const ref=p.fans.cycle
    for(const name of blend?['corner']:['corner','length']){
      const m=p.fans[name],a=m?.diagonal
      if(a?.method!==name||a.fixed!==p.geometry.cycle.vertices||
          !count(a.cells)||!count(a.flipped)||a.flipped<1||!count(a.protected)||
          a.flipped+a.protected>a.cells||a.cells!==p.fans.corner.diagonal.cells||
          a.crossingMm?.length!==3||!a.crossingMm.every((x,i)=>Number.isFinite(x)&&x>=0&&
            (!i||x>=a.crossingMm[i-1]))||m?.active!==ref?.active||
          p.geometry[name].vertices!==a.fixed)throw Error('Different diagonal comparison')
    }
    for(const name of order){
      const f=p.fans[name],q=f?.directions,r=f?.dense
      if(blend)checkTransfer(p,name,count)
      if(!q||!r||!count(r.count)||!r.count||r.count!==ref.dense.count||r.within?.length!==3||
          !r.within.every((v,i)=>count(v)&&v<=r.count&&(!i||v>=r.within[i-1]))||
          ![r.median,r.mean].every(v=>Number.isFinite(v)&&v>=0&&v<=180)||
          !/^[a-f0-9]{64}\.png$/.test(q.image)||!count(q.held)||!q.held||q.held>q.available||
          q.available!==ref.directions.available||q.held!==ref.directions.held||
          !count(q.available)||q.available>p.methods[name].covered||
          q.resolved?.length!==3||q.confirmed?.length!==3||
          !q.confirmed.every((n,i)=>count(n)&&n<=q.available&&(!i||n>=q.confirmed[i-1])&&
            count(q.resolved[i])&&q.resolved[i]<=n))
        throw Error('Invalid comparison across scales')
      for(const area of ['mouth','eyes','mouthBox']){
        const spot=q.severe?.[area]
        if(!count(spot?.count)||!count(spot.held)||spot.held<1||spot.held>spot.count||
           spot.held!==ref.directions.severe[area].held||!valid(spot.median)||
           spot.fullMedian?.length!==2||!spot.fullMedian.every(Number.isFinite)||
           spot.closer?.length!==2||!spot.closer.every(n=>count(n)&&n<=spot.held))
          throw Error('Invalid normal check at a face feature')
      }
    }
  }else if(p.fans){
    for(const name of additions){
      const m=p.fans[name],ref=p.fans.lines
      if(!count(m?.active)||m.active!==ref?.active||!m.active||!count(m.protected)||
         m.protected+m.active!==p.geometry[name].vertices||
         name!=='lines'&&(!count(m.edited)||m.edited>m.active||
           m.moveMm?.length!==3||!m.moveMm.every(x=>Number.isFinite(x)&&x>=0)))
        throw Error('Different protected vertices')
    }
  }
  if(p.changes)for(const id of order){
    for(const region of ['hand0','hand1','head','foot0','foot1']){
      for(const field of ['quiet','repeated']){
        const r=p.changes[id]?.[region]?.[field]
        if(!count(r?.count)||!r.count||r.count!==p.changes.fixed?.[region]?.[field]?.count||
           !count(r.seen)||r.seen<1||r.seen>r.count||!count(r.within2)||r.within2>r.seen||
           !Number.isFinite(r.median)||!Number.isFinite(r.p90)||r.p90<r.median||r.median<0||
           field==='repeated'&&!Number.isFinite(r.projection))
          throw Error('Missing comparison of local changes')
      }
    }
  }
}

function checkContour(p,count,crown){
  const trials=crown?['opening','capplanes','captaut','capturn','scalp']:
    ['headrange','rimfree','rimtight','rimdepth','rimforce','opening']
  const first=trials[0],field=crown?'scalp':'opening'
  const base=p.fans[first][field],origin=p.geometry[first]
  const spread=(a,n)=>Array.isArray(a)&&a.length===n&&a.every((t,i)=>Number.isFinite(t)&&t>=0&&(!i||t>=a[i-1]))
  const matches=(a,n)=>count(a)&&a<=n
  for(const name of trials){
    const t=p.fans[name]?.[field],r=t?.rays,d=t?.density
    if(!matches(t?.edited,origin?.vertices)||(t.edited===0)!==(name===first)||
       !matches(t.inherited,origin?.boundaryVertices)||t.inherited!==base.inherited||
       !matches(t.edge,t.edited)||!matches(t.edge+t.inherited,origin?.boundaryVertices)||
       p.geometry[name]?.vertices!==origin?.vertices||!count(t.count)||!t.count||
       t.count!==base.count||!matches(t.sharp,t.count)||!spread(t.turns,3)||t.turns[2]>180||
       !spread(t.shiftMm,4)||!count(r?.count)||!r.count||r.count!==base.rays?.count||
       ![r.first,r.mean,r.normal].every(n=>matches(n,r.count))||!matches(r.both,Math.min(r.first,r.normal))||
       !matches(r.joint,Math.min(r.both,r.mean))||!spread(r.firstMm,4)||
       !count(d?.count)||!d.count||!matches(d.back,d.count)||!matches(d.grazing,d.count-d.back)||
       JSON.stringify(d)!==JSON.stringify(base.density))
      throw Error('Invalid contour measurements')
    for(const key of crown?['held','free','left','right']:['held','arms']){
      const h=t[key]
      if(!count(h?.count)||!h.count||h.count!==base[key]?.count||!matches(h.within1,h.count)||
         !matches(h.within5,h.count)||!matches(h.both,Math.min(h.within1,h.within5))||!spread(h.absoluteMm,3))
        throw Error('Missing reserved contour measurements')
    }
    if(crown&&(!spread(t.nearestMm,3)||!spread(t.spanMm,3)||t.left.count+t.right.count!==t.held.count||
       t.free.count>t.held.count||![t.whole,t.crop,t.dense,t.wide,t.rawWide].every(n=>matches(n,d.count))))
      throw Error('Inconsistent scalp samples')
    for(const key of crown?[null]:['steep','flank','left','right']){
      const f=crown?t:t[key],ref=crown?base:base[key]
      if(!crown&&(!count(f?.count)||!f.count||f.count!==ref?.count||![f.whole,f.crop,f.dense].every(n=>matches(n,f.count))))
        throw Error('Changed arm test region')
      for(const field of ['faces','clay']){
        const a=f[field]
        if(!count(a?.pairs)||!a.pairs||a.pairs!==ref[field]?.pairs||!matches(a.large,a.pairs)||
           !matches(a.repeated,a.pairs)||a.repeated!==ref[field]?.repeated||!matches(a.kept,a.repeated))
          throw Error('Invalid turn beside an open contour')
      }
    }
  }
  return trials
}

// These are arrays from the fit, not the display or the scoring image.
export function inputLayer(maps,view){
  const p=maps?.inputs
  if(!p||!view.feed||view.page!=='sculpt'||view.before||!['normal','depth'].includes(view.source))return null
  const local=view.feed==='rotation'||view.feed==='localchart'||view.feed==='contacts'
  if(local&&(view.source!=='normal'||!view.crop))return null
  if(!local&&view.crop)return null
  if(view.feed==='coverage')return p.coverage||null
  const group=local?p.local[view.region]:p[view.source]
  return group&&Object.hasOwn(group,view.feed)?group[view.feed]:null
}

export function checkInputs(m,mesh){
  const f=m.inputs
  if(f.schema!==1||f.mesh!==mesh||f.photo!==m.photo||f.samples!==m.samples||
    f.block!==m.block||f.states?.length!==5||f.states.some(v=>typeof v!=='string')||
    f.heights?.length!==3||!f.heights.every(digest))throw Error('Different solver inputs')
  function verify(group,names,channels,box){
    if(!group||Object.keys(group).length!==names.length)throw Error('Missing solver stages')
    for(const name of names){
      const g=group[name]
      if(!g||g.channels!==channels||![4,8].includes(g.width)||!digest(g.data)||!digest(g.flags)||
         !/^[a-f0-9]{64}\.png$/.test(g.image)||!g.tiles||!Object.values(g.tiles).every(digest)||
         g.size?.length!==2||!g.size.every(n=>Number.isSafeInteger(n)&&n>0)||
         g.box?.length!==4||!g.box.every((v,i)=>v===box[i])||
         g.counts?.length!==f.states.length||!g.counts.every(n=>Number.isSafeInteger(n)&&n>=0)||
         g.counts.reduce((a,b)=>a+b,0)!==g.size[0]*g.size[1]||!g.counts[1])throw Error('Invalid input grid · '+name)
    }
  }
  const box=m.items.frame.box
  verify(f.depth,['body','repeat','chart','bias','support','integrated','paired','bounded',
                  'rim','secondrim','offset0','offset1','offset2','offset3'],1,box)
  verify(f.normal,['body','chart','support','fingers','normal1024','normal1536','detail'],3,box)
  if(f.coverage){
    const c=f.coverage
    const [_,measured,inferred,cut]=c.counts
    if(!digest(c.data)||!/^[a-f0-9]{64}\.png$/.test(c.image)||
      c.counts.length!==4||!c.counts.every(n=>Number.isSafeInteger(n)&&n>=0)||
      measured!==f.depth.rim.counts[1]||inferred!==f.depth.rim.counts[2]||
      cut!==f.depth.body.counts[1]-measured||c.counts.reduce((a,b)=>a+b,0)!==c.size[0]*c.size[1]||
      c.size.length!==2||c.size.some((n,i)=>n!==f.depth.body.size[i]))throw Error('Different coverage grid')
  }
  if(f.comparison){
    const c=f.comparison
    if(!f.trace||!digest(c.data)||c.image!==m.items.frame.depth||!(/^[a-f0-9]{64}\.png$/).test(c.previous)||
       c.curve?.length!==2||c.curve.some((n,i)=>n!==f.curve[i])||
       ![c.maximum,c.changed].every(n=>Number.isSafeInteger(n)&&n>=0)||c.maximum>255||
       c.changed>m.items.frame.size[0]*m.items.frame.size[1])throw Error('Different depth scale for the original')
  }
  if(f.trace){
    const t=f.trace
    if(!f.coverage||![t.zero,t.scale,t.maxDistancePx].every(Number.isFinite)||!(t.scale>0)||
      t.shape?.length!==2||t.shape.some((n,i)=>n!==f.depth.body.size[1-i]||n!==2*m.items.frame.size[1-i])||
      t.box?.length!==4||t.box.some((n,i)=>n!==box[i])||
      ![t.borrowed,t.removed,t.restored,t.partial,t.count].every(n=>Number.isSafeInteger(n)&&n>=0)||
      t.borrowed!==f.normal.support.counts[2]||t.borrowed-t.removed!==f.coverage.counts[2]||
      t.count!==t.borrowed+t.restored||t.partial+t.restored>f.depth.body.counts[1]||
      !Object.keys(t.tiles||{}).length||!Object.values(t.tiles).every(digest))
      throw Error('Different source of the body samples')
  }
  if(f.normal.body.flags!==f.depth.body.flags||f.depth.repeat.flags!==f.depth.body.flags||
    f.depth.rim.flags!==f.depth.secondrim.flags)throw Error('Different body sample selection')
  for(const [name,item] of Object.entries(m.items)){
    if(!item.aligned)continue
    const group=f.local?.[name]
    const q=group?.contacts
    verify(group,q?['rotation','localchart','contacts']:['rotation','localchart'],3,item.box)
    if(q){
      const r=q.readings,[x,y,u,v]=q.box
      if(!['hand0','hand1'].includes(name)||q.size[0]!==u-x||q.size[1]!==v-y||q.units!=='direction'||
        q.states?.length!==5||!q.states.every(s=>typeof s==='string'&&s)||!q.counts[2]||
        r?.block!==f.block||r.count!==q.size[0]*q.size[1]-q.counts[0]||r.shape?.[0]!==q.size[1]||
        r.shape?.[1]!==q.size[0]||r.box?.length!==4||r.box.some((v,i)=>v!==q.box[i])||
        !Object.keys(r.tiles||{}).length||!Object.values(r.tiles).every(digest))
        throw Error('Different finger input samples')
    }
    if(group.rotation.image!==item.aligned||[group.rotation,group.localchart].some(g=>g.size.some((v,i)=>v!==item.size[i])))
      throw Error('Different close-up inputs')
  }
}

// A trial may move inside the saved matte only at explicitly traced gaps.
// Keep the original masks, sample counts and review links independent.
export function contourCuts(fit,size){
  const c=fit.contact,t=fit.topology
  if(!c){
    if(t)throw Error('Missing trial contact evidence')
    return []
  }
  const int=n=>Number.isSafeInteger(n)&&n>=0
  if(!fit.changes||!t||t.components!==1||t.nonmanifoldEdges!==0||
     ![t.vertices,t.triangles,t.boundaryEdges,c.total].every(n=>int(n)&&n>0)||
     !['keep','colour'].includes(c.choice)||!int(c.lost)||c.lost>c.total||
     c.choice==='keep'&&c.lost||!Array.isArray(c.cells)||!c.cells.length||
     !int(c.holes)||c.holes>c.cells.length)throw Error('Invalid trial contact evidence')
  const [w,h]=size
  const indices=[]
  let scored=0
  for(const entry of c.cells){
    if(!['hand0','hand1'].includes(entry.region)||!Array.isArray(entry.xy)||entry.xy.length!==2||
       entry.xy.some((x,i)=>!int(x)||x>=size[i])||!int(entry.pixels)||!int(entry.scored)||
       !Array.isArray(entry.inside)||entry.inside.length>entry.pixels)
      throw Error('Invalid hand opening')
    scored+=entry.scored
    for(const n of entry.inside){
      if(!int(n)||n>=w*h||Math.hypot(n%w-entry.xy[0],Math.floor(n/w)-entry.xy[1])>5)
        throw Error('Unexplained removal outside the opening')
      indices.push(n)
    }
  }
  if(scored!==c.lost||new Set(indices).size!==indices.length)
    throw Error('Different scored or removed samples')
  return indices.sort((a,b)=>a-b)
}

function checkNativeMaps(front,count){
  const m=front.nativeMaps,frames=front.pairs.fans[front.choice].crops
  if(m.photo!==front.sensors.source||m.samples!==front.samples||m.block!==96||
     m.reasons?.length!==8||m.reasons.some(v=>typeof v!=='string'))throw Error('Different native observations')
  if(m.inputs)checkInputs(m,front.sections?.mesh)
  if(m.inspection||m.outline){
    const t=m.inspection
    if(!t||!digest(t.paths)||!(/^[a-f0-9]{64}\.glb$/).test(t.mesh)||
       ![m.outline,t.margin,t.previous].every(k=>/^[a-f0-9]{64}\.png$/.test(k))||
       new Set([m.outline,t.margin,t.previous]).size!==3)
      throw Error('Invalid photo outline or exported mesh')
    for(const key of ['frame','torso',...Object.keys(frames),'face','crown','earLeft','earRight','chin','floor']){
      const row=t.regions?.[key],sample=t.health?.[key],item=m.items?.[key]
      if(!row||!count(row.scans)||!count(row.clear)||!row.clear||row.clear>row.scans||
         !count(row.common)||!row.common||row.common>row.clear||
         ![row.restored,row.hidden,row.uncertainPx].every(n=>count(n))||
         item&&(!item.box.every((v,i)=>v===row.box?.[i])||!count(sample?.inside)||!sample.inside||
           sample.total!==item.size[0]*item.size[1]||sample.inside>sample.total||sample.bad!==0))
        throw Error('Different outline inspection window')
      for(const name of ['photo','previous','sculpt']){
        const q=row.errors?.[name],c=row.commonErrors?.[name]
        if(!q||!c||![q.inward,q.outward,q.unclear].every(n=>count(n))||
           q.inward+q.outward+q.unclear>row.clear||!Number.isFinite(c.meanPx)||c.meanPx<0)
          throw Error('Invalid edge measurements')
      }
    }
    if(t.previews){
      for(const key of ['frame',...Object.keys(frames)]){
        const v=t.previews[key],row=m.items[key]
        if(!v||!(/^[a-f0-9]{64}\.png$/).test(row.scoreMask)||row.scoreMask===m.outline||
           ![v.photo,v.scored,v.both,v.lost,v.outside].every(n=>count(n))||
           v.scored!==row.counts.Included||v.both+v.lost!==v.photo||v.both+v.outside!==v.scored||
           v.photo!==t.health[key].inside)
          throw Error('Invalid scoring mask')
      }
    }
    const fit=t.trial
    if(fit){
      if(fit.base!==t.mesh||fit.base!==front.sections.mesh||fit.alpha!==m.outline||
         fit.locked!==m.inputs?.depth?.rim?.counts[1]||!count(fit.moved)||!fit.moved||
         !(/^[a-f0-9]{64}\.glb$/).test(fit.mesh)||fit.mesh===t.mesh||!digest(fit.paths)||
         front.order.includes('contour'))throw Error('Different contour trial or input grid')
      const size=m.items.frame.box.slice(2)
      const cuts=contourCuts(fit,size)
      for(const [name,region] of Object.entries(t.regions)){
        const q=fit.regions?.[name],r=region.commonErrors.sculpt
        const [x,y,u,v]=region.box
        const inside=cuts.filter(n=>n%size[0]>=x&&n%size[0]<u&&Math.floor(n/size[0])>=y&&Math.floor(n/size[0])<v).length
        if(!q||q.count!==region.common||q.prior!==r.inward+r.outward||
           fit.changes&&(!count(q.inward)||!count(q.outward)||q.cutSubject!==inside||q.extendOutside||
             q.inward<inside||q.after!==q.before-q.inward-q.outward+2*inside)||
           ![q.now,q.introduced,q.repaired].every(v=>count(v)&&v<=region.common)||
           q.now!==q.prior+q.introduced-q.repaired)throw Error('Invalid outline trial counts')
      }
    }
    const crown=t.turns?.crown
    if(!crown||!count(crown.measured)||!crown.measured||crown.measured>t.regions.crown.clear||
      crown.turnPx?.length!==3||!crown.turnPx.every((n,i)=>Number.isFinite(n)&&(!i||n>=crown.turnPx[i-1])))
      throw Error('Invalid crown measurements')
  }
  for(const name of ['frame','torso',...Object.keys(frames)]){
    const row=m.items?.[name],item=frames[name]
    if(row?.size?.length!==2||row.size.some(v=>!count(v)||!v)||row.box?.length!==4||
       !row.box.every((v,i)=>count(v)&&v<=front.sensors.size[i%2]&&(i<2||v>row.box[i-2]))||
       !['normal','depth',...(item?['aligned']:[])].every(k=>/^[a-f0-9]{64}\.png$/.test(row[k]))||
       !m.reasons.every(k=>count(row.counts?.[k]))||
       m.reasons.reduce((s,k)=>s+row.counts[k],0)!==row.size[0]*row.size[1]||
       item&&(!item.box.every((v,i)=>v===row.box[i])||row.counts.Included!==item.count)||
       name==='frame'&&row.box.some((v,i)=>v!==[0,0,...front.sensors.size][i])||
       Object.keys(row.tiles||{}).length!==Math.ceil(row.size[0]/m.block)*Math.ceil(row.size[1]/m.block)||
       !Object.values(row.tiles).every(digest))throw Error('Invalid original prediction grid')
  }
}

function checkShift(front,count){
  const p=front.pairs,base=p.fans.scalp.shift
  const trials=['scalp','directpull','framepull','firmer','guardedshift']
  const extra=['shortspan','allspan','multispan','headguard','safespan']
  const split=front.choice==='sides',refined=split||front.choice==='bends'
  const contactKeys=['bends','looseseams','seams',...(p.fans.longsides?['longsides']:[]),'sides']
  const banks=refined||front.choice==='banks',coupled=!!p.fans.hinges?.profiles,joint=banks||front.choice==='joint'
  if(coupled)extra.push('firmspan','hinges')
  if(joint){
    if(!coupled)throw Error('Missing joint fit parent')
    extra.push('loose','fine','joint')
    if(banks)extra.push('boundedbanks','banks')
    if(refined)extra.push('localbend','bends')
    if(split)extra.push(...contactKeys.slice(1))
  }
  const spans=!!p.fans.safespan?.profiles
  if((coupled&&(!spans||!joint&&front.choice!=='hinges'))||(!coupled&&front.choice==='hinges'))
    throw Error('Different shared edge controls')
  if(spans)trials.push(...extra)
  const range=(n,k)=>count(n)&&n<=k
  const ordered=(x,n)=>x?.length===n&&x.every((v,i)=>Number.isFinite(v)&&v>=0&&(!i||x[i-1]<=v))
  for(const name of trials){
    const row=p.fans[name],a=row?.shift,h=a?.held,full=a?.parts?.all,m=front.balance[name]
    if(!a||!m||!range(a.edited,p.geometry[name]?.vertices)||(a.edited===0)!==(name==='scalp')||
       a.inherited!==base.inherited||a.inherited!==p.geometry.scalp.moved||
       !ordered(a.tiltDeg,4)||!ordered(a.shiftMm,4)||!Number.isFinite(a.band?.bandUm)||a.band.bandUm<0||
       !count(h?.count)||!h.count||h.count!==base.held.count||!range(h.within1,h.count)||
       !range(h.within5,h.count)||!range(h.both,Math.min(h.within1,h.within5))||
       !ordered(h.absoluteMm,3)||full?.valid!==m.valid||full.success!==m.allThree[0]||
       full.first!==m.both[0]||full.repeat!==row.repeat[0]||full.missing!==m.measuredMissing||
       full.conflict!==p.methods[name].conflicts[0])throw Error('Different range adjustment')
    if(banks&&['boundedbanks','banks'].includes(name)){
      if(!a.rimChange||!range(a.rimChange,p.geometry[name].boundaryVertices))
        throw Error('Different jaw boundary')
    }else if(refined&&['localbend','bends'].includes(name)){
      if(a.rimChange!==0||p.geometry[name].minimumJawMm!==p.geometry.banks.minimumJawMm)
        throw Error('Hand or foot changed the outline or jaw')
    }else if(split&&name!=='bends'&&contactKeys.includes(name)){
      const sample=p.geometry[name],prior=p.geometry.bends
      if(!a.rimChange||!range(a.rimChange,sample.boundaryVertices)||
         sample.moved!==prior.moved+a.rimChange||
         sample.minimumJawMm!==prior.minimumJawMm)
        throw Error('Different finger opening')
    }else if(a.rimChange!==undefined)throw Error('Unexpected change to the open boundary')
    if(spans&&extra.includes(name)){
      const q=row.profiles,b=front.balance.guardedshift,seen=m.valid-m.measuredMissing
      if(q?.parent!=='guardedshift'||!range(q.severe,seen)||q.severe!==seen-m.normal[2]||
         !range(q.newSevere,q.severe)||!range(q.resolved,seen-b.normal[2])||
         q.severe-q.newSevere+q.resolved!==seen-b.normal[2]||
         !(q.meanDeg>=0&&q.meanDeg<=q.largestDeg&&q.largestDeg<=180)||
         (['safespan','hinges','joint'].includes(name)&&(q.newSevere||q.resolved)))
        throw Error('Different severe normal misses')
    }
    for(const k of ['all','torso','head','hand0','hand1','foot0','foot1']){
      const r=a.parts[k],ref=base.parts[k]
      const parts=['missing','conflict','depthOnly','normalOnly','combined','success']
      if(!count(r?.valid)||!r.valid||r.valid!==ref?.valid||r.missing!==ref.missing||r.conflict!==ref.conflict||
         ![...parts,'first','repeat'].every(key=>range(r[key],r.valid))||
         parts.reduce((s,key)=>s+r[key],0)!==r.valid||r.success>Math.min(r.first,r.repeat))
        throw Error('Inconsistent front counts')
      if(k==='all'||k==='torso')continue
      const w=a.wide?.[k],v=base.wide?.[k]
      if(!count(w?.count)||!w.count||w.count!==v?.count||!range(w.seen,w.count)||
         ![w.raw,w.aligned].every(x=>range(x?.within,w.seen))||
         !['repeated','quiet'].every(key=>w[key]?.count===v[key]?.count&&range(w[key]?.seen,w[key]?.count)&&
           range(w[key]?.within2,w[key]?.seen)))throw Error('Missing second-grid checks')
    }
  }
  if(front.sections){
    const t=front.sections
    if(front.nativeMaps)checkNativeMaps(front,count)
    if(front.banks){
      const f=front.banks,g=t.grids?.frame,j=f.jaw,v=j?.table
      if(!banks||refined||front.refinement||front.joint||!g||!v||!digest(f.earlier)||f.block!==t.block||f.mesh!==t.mesh||
         f.parent!==t.prior?.mesh||!j.observed||!range(j.observed,g.count-g.missing)||v.count!==j.observed||
         !range(j.support,j.observed)||JSON.stringify(v.shape)!==JSON.stringify(g.shape)||
         JSON.stringify(v.box)!==JSON.stringify(g.box)||!Object.values(v.tiles||{}).every(digest)||
         !Object.keys(v.tiles||{}).length||j.worst?.photo?.length!==2||
         !j.worst.photo.every((u,i)=>range(u,t.size[i]-1))||
         ![j.worst.original,j.worst.mean,j.worst.raw,j.worst.head].every(Number.isFinite))
        throw Error('Different jaw measurements')
      for(const name of ['joint','boundedbanks','banks']){
        const m=j.methods?.[name],w=m?.wider,c=m?.trace?.clay,r=f.reserve?.[name]
        if(m?.mesh!==front.balance[name].mesh||!range(m.firstLarge,j.observed)||
           !range(m.meanLarge,j.observed)||!range(m.direction,j.observed)||!range(m.severe,j.observed-m.direction)||
           !range(m.near,m.direction)||!range(w?.within,w?.count)||!range(c?.large,c?.pairs)||
           !ordered(m.movement?.mm,3)||!ordered(m.source?.mm,3)||!ordered(m.close?.mm,3)||
           !Number.isFinite(j.worst.heights?.[name])||!r)
          throw Error('Different jaw comparison')
        for(const k of ['head','hand0','hand1','foot0','foot1']){
          const part=r[k]
          if(!part?.count||!count(part.count)||part.count!==f.reserve.joint?.[k]?.count||
             !range(part.both,part.count))throw Error('Different jaw offset controls')
        }
      }
    }else if(front.refinement||front.joint){
      const f=front.refinement||front.joint,g=t.grids?.frame
      if(!joint||banks&&!refined||!g||refined!==!!front.refinement||refined&&front.joint||
          !digest(f.earlier)||f.block!==t.block||f.mesh!==t.mesh||f.parent!==t.prior?.mesh||
          f.count!==g.count-g.missing||!range(f.active,f.count)||!f.active||!count(f.protected)||
          !ordered(f.movementUm,3)||JSON.stringify(f.shape)!==JSON.stringify(g.shape)||
          JSON.stringify(f.box)!==JSON.stringify(g.box)||!Object.values(f.tiles||{}).every(digest)||
          !Object.keys(f.tiles||{}).length)throw Error('Different measured displacement')
      if(refined){
        if(f.active+f.protected!==f.count)throw Error('Missing change at a body point')
        if(split){
          if(!f.contacts||f.turns)throw Error('Missing contact review')
          for(const hand of ['hand0','hand1']){
            const t=f.contacts[hand],layer=front.nativeMaps?.inputs?.local?.[hand].contacts
            if(!layer||!t?.queries||!count(t.queries)||!count(t.visible)||t.visible!==layer.counts[2]||
               t.probe?.length!==2||!t.probe.every((v,i)=>count(v)&&v>=layer.box[i]&&v<layer.box[i+2])||
               !(t.angle>=0&&t.angle<=180))throw Error('Different contact inputs')
            for(const k of contactKeys){
              const r=t.methods?.[k],initial=t.methods?.bends
              if(!r?.gaps||r.gaps.length!==2||!r.gaps.every((g,i)=>g.count===initial.gaps[i].count&&
                 count(g.count)&&g.count>0&&ordered(g.gapMm,3)&&g.gapMm[0]>0)||
                 !ordered(r.movementMm,3)||!range(r.body?.new,r.body?.large)||!range(r.body.disputed,r.body.new)||
                 !range(r.body.resolved,initial.body.large)||r.body.large-r.body.new+r.body.resolved!==initial.body.large)
                throw Error('Inconsistent finger depth order')
              for(const label of ['adjacent','held','raw','wide','body']){
                const item=r[label]
                if(!item?.n||!count(item.n)||item.n!==initial[label].n||!range(item.large,item.n))
                  throw Error('Different finger score')
              }
            }
          }
        }else for(const key of ['hand0','hand1','foot0','foot1']){
          const part=f.turns?.[key]
          for(const method of ['banks','localbend','bends']){
            for(const test of key==='hand0'?['tight','wider','crease']:['tight','wider']){
              const r=part?.[method]?.[test]
              if(!count(r?.count)||!r.count||!range(r.large,r.count)||!ordered(r.degrees,4)||
                  r.count!==part.banks?.[test]?.count||r.degrees[3]>180)throw Error('Different shared edge check')
            }
          }
        }
      }else if(f.parameters?.spacing!==6||!(f.parameters?.stop_degrees>0&&f.parameters.stop_degrees<90))
        throw Error('Different joint displacement')
      for(const key of ['head','hand0','hand1','foot0','foot1']){
        const rows=split?contactKeys:refined?['banks','localbend','bends']:['hinges','joint']
        for(const method of rows){
          const a=f.reserve?.[method]?.[key]
          if(!a||!count(a.count)||!a.count||a.count!==f.reserve[rows[0]][key].count||!range(a.both,a.count))
            throw Error('Different offset comparison regions')
        }
      }
    }else if(joint&&front.nativeMaps)throw Error('Missing joint displacement')
    if(t.schema!==1||t.block!==96||t.mesh!==front.balance[front.choice].mesh||
       t.photo!==front.sensors.source||t.size?.length!==2||t.size.some((v,i)=>v!==front.sensors.size[i])||
       t.inverse!==front.optics.camera.inverse_distance)throw Error('Cross sections belong to a different camera')
    if(spans){
      const b=t.prior
      if(!t.profiles||b?.choice!==(split?'bends':refined?'banks':banks?'joint':joint?'hinges':coupled?'safespan':'guardedshift')||b.mesh!==front.balance[b.choice].mesh||
         b.block!==t.block||b.inverse!==t.inverse||b.photo!==t.photo||
         b.size?.length!==2||b.size.some((v,i)=>v!==t.size[i]))throw Error('Different prior section camera')
    }else if(t.prior)throw Error('No prior surface for this comparison')
    if(t.profiles){
      const a=t.profiles,keys=['body','scalp',...(spans?['guardedshift',...extra]:[front.choice])]
      if(a.schema!==1||a.source!==t.photo||a.samples!==front.samples||
         keys.some(k=>a.meshes?.[k]!==front.balance[k]?.mesh))throw Error('Different profile controls')
      for(const side of ['left','right']){
        let last=0
        for(const name of ['Crease','Upper','Lower']){
          const item=a.eyes?.[side+name]
          if(item?.photo?.length!==2||item.photo[1]<=last||
             item.photo.some((x,i)=>!range(x,t.size[i]-1))||
             [...keys,'wider','close'].some(k=>!(item.turnDeg?.[k]>=0&&item.turnDeg[k]<=180)))
            throw Error('Invalid eyelid measurement')
          last=item.photo[1]
        }
      }
      for(const part of ['head','hand0','hand1','foot0','foot1']){
        const r=a.regions?.[part]
        if(!r||!(Math.abs(r.pitchMm-t.grids?.[part]?.pitchMm)<1e-6))throw Error('Invalid section spacing')
        for(const width of [4,8,12]){
          const v=r.spans?.[width]
          if(!v||!range(v.valid,2*t.grids[part].count)||!range(v.repeated,v.valid)||!range(v.quiet,v.valid-v.repeated)||
             keys.some(k=>!range(v.methods?.[k]?.same,v.repeated)||!range(v.methods[k].similar,v.methods[k].same)||
               !range(v.methods[k].strongOnQuiet,v.quiet)))throw Error('Invalid local relief comparison')
        }
      }
    }
    if(t.offsets||t.grids?.frame?.offsets){
      const parts=p.fans[front.choice].shift.parts
      if(!t.offsets||t.grids?.frame?.offsets!==true)throw Error('Missing depth comparisons')
      for(const k of ['all','incompatible','head','hand0','hand1','foot0','foot1']){
        const m=t.offsets[k],ref=k==='incompatible'?{valid:parts.all.conflict,missing:0}:parts[k]
        const categories=['missing','conflict','depthOnly','normalOnly','combined','success']
        if(!m||m.valid!==ref.valid||m.missing!==ref.missing||
           ![...categories,'first','repeat'].every(id=>range(m[id],m.valid))||
           categories.reduce((s,id)=>s+m[id],0)!==m.valid||m.success>Math.min(m.first,m.repeat))
          throw Error('Inconsistent paired depths')
      }
    }
    for(const name of ['frame','head','hand0','hand1','foot0','foot1']){
      const grid=t.grids?.[name],full=name==='frame',reference=p.fans[front.choice]?.crops?.[name]
      const box=full?[0,0,...t.size]:reference.box
      if(!grid||grid.box?.length!==4||!grid.box.every((v,i)=>v===box[i])||
         grid.shape?.length!==2||!grid.shape.every(v=>Number.isSafeInteger(v)&&v>0)||
         grid.count!==(full?front.methods[front.choice].valid:reference.count)||
         !range(grid.missing,grid.count)||!(grid.pitchMm>0&&Number.isFinite(grid.pitchMm))||
         !Object.keys(grid.tiles||{}).length||!Object.values(grid.tiles).every(digest))
        throw Error('Missing cross-section measurements')
      if(spans){
        const prev=t.prior.grids?.[name]
        if(!prev||['shape','box','count','pitchMm'].some(k=>JSON.stringify(prev[k])!==JSON.stringify(grid[k]))||
           !range(prev.missing,prev.count)||!Object.keys(prev.tiles||{}).length||
           !Object.values(prev.tiles).every(digest))throw Error('Different prior section grid')
      }
    }
  }
  if(p.fans.guardedshift.crops){
    const base=p.fans.guardedshift.crops
    for(const run of front.order){
      for(const k of ['head','hand0','hand1','foot0','foot1']){
        const v=p.fans[run]?.crops?.[k],t=base[k]
        const fixed=['raw','depth','aligned','rotation','box','restored','count','conflicts']
        if(!v||!t||fixed.some(q=>JSON.stringify(v[q])!==JSON.stringify(t[q]))||
           ![v.raw,v.aligned,v.depth].every(x=>x?.match(/^[0-9a-f]{64}\.png$/))||
           v.rotation?.length!==3||!v.rotation.every(Number.isFinite)||
           v.box?.length!==4||!v.box.every(Number.isInteger)||
           !range(v.restored,768*1024)||!range(v.count,768*1024)||!v.count||
           ![v.rawHits,v.alignedHits,v.conflicts].every(n=>range(n,v.count))||
           !range(v.both,Math.min(v.alignedHits,v.count-v.conflicts)))throw Error('Different crop registration')
      }
    }
  }
  return trials
}

function checkPatches(p,count){
  const base=p.fans.arcs.patch
  const spread=(a,n)=>Array.isArray(a)&&a.length===n&&a.every((t,i)=>Number.isFinite(t)&&t>=0&&(!i||t>=a[i-1]))
  const matches=(a,n)=>count(a)&&a<=n
  for(const name of ['arcs','heights','frameguard','windows','headrange']){
    const t=p.fans[name]?.patch,h=t?.held,w=t?.wide,r=t?.band
    if(!matches(t?.edited,p.geometry.arcs?.vertices)||(t.edited===0)!==(name==='arcs')||
       !matches(t.inherited,p.geometry.arcs?.boundaryVertices)||t.inherited!==base.inherited||
       p.geometry[name]?.vertices!==p.geometry.arcs?.vertices||
       !spread(t.shiftMm,3)||!spread(t.tilt,4)||!matches(t.precise,base.all?.count)||t.precise!==base.precise||
       !count(h?.count)||!h.count||h.count!==base.held?.count||
       !matches(h.within1,h.count)||!matches(h.within5,h.count)||!matches(h.both,Math.min(h.within1,h.within5))||
       !count(w?.count)||!w.count||w.count!==base.wide?.count||!matches(w.raw,w.count)||!matches(w.aligned,w.count)||
       !count(r?.count)||!r.count||r.count!==base.band?.count||!Number.isFinite(r.bandUm)||r.bandUm<0)
      throw Error('Invalid comparison of local depth and direction')
    for(const key of ['head','hand0','hand1','foot0','foot1','all']){
      const a=key==='all'?t.all:t.windows?.[key],ref=base.windows?.[key==='all'?'head':key]
      if(!count(a?.count)||!a.count||a.count!==ref?.count||
         ![a.normal,a.mean,a.first].every(v=>matches(v,a.count))||
         !matches(a.both,Math.min(a.normal,a.first))||!matches(a.repeated,Math.min(a.normal,a.mean))||
         !matches(a.joint,Math.min(a.both,a.repeated))||![a.firstMm,a.meanMm,a.degrees].every(b=>spread(b,4))||
         key==='all'&&a.joint>t.windows.head.joint||
         key!=='all'&&key!=='head'&&name!=='windows'&&JSON.stringify(a)!==JSON.stringify(ref))
        throw Error('Different patch measurements')
    }
  }
}

function checkArcs(p,count){
  const base=p.fans.perimeter.arcs
  const atMost=(v,n)=>count(v)&&v<=n
  const series=(a,n,min=0)=>Array.isArray(a)&&a.length===n&&a.every((v,i)=>Number.isFinite(v)&&v>=min&&(!i||v>=a[i-1]))
  for(const name of ['perimeter','capped','shortarc','twoway','arcs']){
    const t=p.fans[name]?.arcs,r=t?.rays,b=t?.held
    if(!count(r?.count)||!r.count||r.count!==base.rays?.count||
        !['normal','depth','repeat','both','common'].every(k=>atMost(r[k],r.count))||
        r.both>Math.min(r.depth,r.normal)||r.common>Math.min(r.repeat,r.both)||
        !atMost(t.edited,r.count)||(t.edited===0)!==(name==='perimeter')||!series(t.shiftMm,3)||
        !atMost(t.inherited,p.geometry.perimeter?.boundaryVertices)||t.inherited!==base.inherited||
        p.geometry[name]?.vertices!==p.geometry.perimeter?.vertices||
        !count(b?.count)||!b.count||b.count!==base.held?.count||
        !atMost(b.within1,b.count)||!atMost(b.within5,b.count)||!atMost(b.both,Math.min(b.within1,b.within5)))
      throw Error('Invalid edge adjustment')
    for(const step of [4,8]){
      const row=t.slopes?.[step]
      if(!atMost(row?.count,b.count)||!row.count||row.count!==base.slopes?.[step]?.count||
          !atMost(row.within,row.count)||!series(row.degrees,3))
        throw Error('Missing withheld depth slope')
    }
    for(const side of ['Left','Right']){
      const row=t.native?.[side],ref=base.native?.[side],a=t.crossings?.[side]
      if(!count(row?.planes?.count)||!row.planes.count||row.planes.count!==ref?.planes?.count||
          !series(row.along,3)||!atMost(row.cropWithin,4*row.planes.count)||
          !count(a?.total)||!atMost(a.seen,a.total)||!atMost(a.excess,a.seen)||!atMost(a.selected,a.seen)||
          JSON.stringify(a)!==JSON.stringify(base.crossings[side]))
        throw Error('Missing colour crossings')
      for(const field of ['planes','clay','crop','source']){
        const m=row[field]
        if(m?.count!==row.planes.count||!atMost(m.large,m.count)||!atMost(m.severe,m.large)||
            !series(m.degrees,3,-180)||!series(m.flank,2))
          throw Error('Different native colour tests')
      }
    }
  }
}

function checkOutline(p,count){
  const base=p.fans.web.outline
  const atMost=(v,n)=>count(v)&&v<=n
  for(const name of ['web','border','direct','resist','perimeter']){
    const t=p.fans[name]?.outline,r=t?.rays,b=t?.reserved
    if(!count(r?.count)||!r.count||r.count!==base.rays?.count||
        !['normal','depth','repeat','both','common'].every(k=>atMost(r[k],r.count))||
        r.both>Math.min(r.depth,r.normal)||r.common>Math.min(r.repeat,r.both)||
        !atMost(t.edited,p.geometry.web?.vertices)||!atMost(t.edge,t.edited)||
        !atMost(t.edge+t.pinned,p.geometry.web?.boundaryVertices)||!count(t.pinned)||
        (t.edited===0)!==(name==='web')||(t.edge===0)!==(name==='web')||
        ![t.maxMm,t.maxUm].every(v=>Number.isFinite(v)&&v>=0)||t.maxUm>2||
        p.geometry[name]?.vertices!==p.geometry.web?.vertices||
        !count(b?.count)||!b.count||b.count!==base.reserved?.count||
        !atMost(b.within1,b.count)||!atMost(b.within5,b.count)||!atMost(b.both,Math.min(b.within1,b.within5)))
      throw Error('Invalid hand outline')
    for(const id of ['hand0','hand1']){
      const hand=t.hands?.[id],ref=base.hands?.[id],s=hand?.steps,w=hand?.wide
      if(!count(s?.total)||!s.used||!atMost(s.used,s.total)||s.total!==ref?.steps?.total||
          s.used!==ref.steps.used||!count(w?.count)||!w.count||w.count!==ref.wide?.count||
          !atMost(w.seen,w.count))
        throw Error('Missing hand outline observations')
      for(const row of [s.planes,s.clay]){
        if(!atMost(row?.large,s.used)||!atMost(row.severe,row.large)||!Number.isFinite(row.p95))
          throw Error('Missing hand outline steps')
      }
      for(const row of [w.raw,w.aligned]){
        if(!atMost(row?.within,w.seen)||!atMost(row.severe,w.seen-row.within)||
            !Array.isArray(row.degrees)||row.degrees.length!==2||
            !row.degrees.every((v,i,a)=>Number.isFinite(v)&&v>=0&&v<=180&&(!i||v>=a[i-1])))
          throw Error('Missing wider outline check')
      }
    }
  }
}

function checkFingers(p,count){
  const base=p.fans.shared.fingers
  const atMost=(v,n)=>count(v)&&v<=n
  for(const name of ['shared','anchored','excess','force','web']){
    const t=p.fans[name]?.fingers,r=t?.rays,b=t?.reserved
    if(!count(r?.count)||!r.count||r.count!==base.rays?.count||
        !['depth','repeat','normal','both','common'].every(k=>atMost(r[k],r.count))||
        r.both>Math.min(r.depth,r.normal)||r.common>Math.min(r.repeat,r.both)||
        !atMost(t.changed,p.geometry.shared?.vertices)||(t.changed===0)!==(name==='shared')||
        p.geometry[name]?.vertices!==p.geometry.shared?.vertices||
        !count(b?.count)||!b.count||b.count!==base.reserved?.count||
        !atMost(b.within1,b.count)||!atMost(b.within5,b.count)||!atMost(b.both,Math.min(b.within1,b.within5)))
      throw Error('Invalid finger comparison')
    const hands=['hand0','hand1'].map(id=>{
      const hand=t.hands?.[id],wide=hand?.wider,ref=base.hands?.[id]
      if(!Array.isArray(hand?.traces)||!hand.traces.length||hand.traces.length!==ref?.traces?.length||
          !count(wide?.count)||wide.count!==ref.wider?.count||!atMost(wide.seen,wide.count)||
          !atMost(wide.raw?.within,wide.seen)||!atMost(wide.aligned?.within,wide.seen))
        throw Error('Missing wider hand check')
      for(const field of ['quiet','repeated']){
        const m=wide[field]
        if(!atMost(m?.count,wide.count)||m.count!==ref.wider[field]?.count||
            !atMost(m.seen,m.count)||!atMost(m.within2,m.seen))
          throw Error('Inconsistent held bends')
      }
      return hand
    })
    for(const field of ['planes','clay']){
      const rows=hands.flatMap(hand=>hand.traces.map(line=>line[field]))
      const v=t[field]
      if(!rows.every(d=>count(d?.count)&&d.count>8&&d.pairs===d.count-8&&atMost(d.large,d.pairs)&&
          atMost(d.within,d.count)&&atMost(d.clear,d.pairs)&&atMost(d.clearLarge,Math.min(d.clear,d.large))&&
          Number.isFinite(d.p95))||
          !['pairs','large','count','within','clear','clearLarge'].every(k=>v?.[k]===rows.reduce((s,d)=>s+d[k],0))||
          v.count!==base.planes?.count)
        throw Error('Mismatched paths along fingers')
    }
  }
}

function checkBroad(p,count){
  const base=p.fans.inset.broad
  const spread=a=>Array.isArray(a)&&a.length===4&&
    a.every((t,i)=>Number.isFinite(t)&&t>=0&&(!i||t>=a[i-1]))
  const extra=p.fans.guarded?['shared','guarded']:[]
  if(extra.length){
    const shift=base.origin?.inset,chord=shift?.chords?.[4]
    if(!count(shift?.count)||!shift.count||!count(shift.calibration)||!shift.calibration||
        !Number.isFinite(shift.shiftMm)||!count(chord?.count)||!chord.count||
        ![4,16,32].every(k=>{const r=shift.chords[k]
          return count(r?.count)&&r.count>0&&count(r.within)&&r.within<=r.count})||
        ![shift.raw,shift.relative].every(s=>count(s?.within)&&s.within<=shift.count))
      throw Error('Missing foot depth controls')
  }
  for(const name of ['inset','shorter','longer','room','broad',...extra]){
    const row=p.fans[name]?.broad
    if(extra.length){
      const h=row?.blocks
      if(!count(h?.count)||!h.count||h.count!==base.blocks?.count||
        !['within1','within5','both'].every(k=>count(h[k])&&h[k]<=h.count)||
        h.both>Math.min(h.within1,h.within5))throw Error('Missing reserved depth check')
    }
    if(!row||!count(row.planes)||!row.planes||row.planes!==base.planes||!spread(row.turn)||
       !count(row.changed)||row.changed>row.all?.count||(name==='inset')!==(row.changed===0)||
       p.geometry[name]?.vertices!==p.geometry.inset?.vertices)
      throw Error('Invalid body displacement')
    for(const k of ['visible','all']){
      const r=row[k]
      if(!count(r?.count)||!r.count||r.count!==base.all?.count||
        !['normal','first','mean','both','repeated','joint'].every(t=>count(r[t])&&r[t]<=r.count)||
        r.both>Math.min(r.first,r.normal)||r.repeated>Math.min(r.mean,r.normal)||
        r.joint>Math.min(r.both,r.repeated)||![r.firstMm,r.meanMm,r.degrees].every(spread))
        throw Error('Missing range or direction on a body ray')
    }
    for(const k of ['whole','band']){
      const r=row[k]
      if(!count(r?.count)||!r.count||r.count!==base[k]?.count||
         ![r.bandUm,r.totalUm].every(x=>Number.isFinite(x)&&x>=0)||r.bandUm>r.totalUm)
        throw Error('Different sampling for the repeating depth pattern')
    }
  }
}

function checkChin(p,count){
  const fans=p.fans,base=fans.adaptive.chin
  for(const name of ['adaptive','divided','unsplit','chin',...(fans.inset?['inset']:[])]){
    const row=fans[name]?.chin,r=row?.rays,held=row?.held
    if(!count(r?.count)||!r.count||r.count!==base.rays?.count||
        !count(row.added)||row.added!==p.geometry[name]?.vertices-p.geometry.adaptive?.vertices||
        !['depth','repeat','normal','both','common'].every(k=>count(r[k])&&r[k]<=r.count)||
        r.both>Math.min(r.depth,r.normal)||r.common>Math.min(r.repeat,r.both)||
        !count(held?.count)||!held.count||held.count!==base.held?.count||
        !count(held.within)||held.within>held.count||
        !Number.isFinite(held.median)||held.median<0||!Number.isFinite(held.p95)||held.p95<held.median)
      throw Error('Invalid jaw comparison')
    for(const k of ['planes','clay']){
      const trace=row[k]
      if(!count(trace?.count)||trace.count!==base.planes?.count||!count(trace.within)||
          trace.within>trace.count||!count(trace.pairs)||trace.pairs!==trace.count-8||
          !count(trace.large)||trace.large>trace.pairs||!Number.isFinite(trace.p95))
        throw Error('Different traces along the jaw')
    }
  }
}

function checkNeck(p,count){
  const fans=p.fans,base=fans.protect.neck
  for(const name of ['protect','loose','firm','neck',...(fans.adaptive?['adaptive']:[])]){
    const local=fans[name]?.neck,r=local?.rays
    if(!count(r?.count)||!r.count||r.count!==base.rays?.count||
        !count(local.edited)||local.edited>p.geometry.protect?.vertices||
        (local.edited>0)!==(name!=='protect')||
        !['depth','repeat','normal','every','both','common'].every(k=>count(r[k])&&r[k]<=r.count)||
        r.every>r.normal||r.both>Math.min(r.depth,r.normal)||r.common>Math.min(r.every,r.depth,r.repeat)||
        !count(local.extra?.large)||!count(local.extra.seen)||local.extra.large>local.extra.seen)
      throw Error('Invalid neck measurement')
    for(const k of ['quiet','repeated']){
      const row=local[k]
      if(!count(row?.count)||!row.count||row.count!==base[k]?.count||
          !count(row.seen)||row.seen>row.count||!count(row.within2)||row.within2>row.seen||
          !Number.isFinite(row.median)||row.median<0||!Number.isFinite(row.p90)||row.p90<row.median)
        throw Error('Invalid evidence below the jaw')
    }
  }
}

function checkUnderarms(p,count){
  const fans=p.fans,base=fans.tangent
  const degrees=v=>Number.isFinite(v)&&v>=0&&v<=180
  for(const name of ['tangent','shared','planes','grazing','protect']){
    const entry=fans[name],a=entry?.adjustment
    if(name!=='tangent'&&(!count(a?.selected)||!count(a.changed)||!a.changed||
       a.changed>a.selected||a.selected>p.geometry.tangent.vertices||!count(a.unpaired)||
       a.unpaired>=a.selected||(name==='shared')!==(a.unpaired===0)||
       a.selected-a.unpaired!==fans.shared.adjustment.selected||name!=='shared'&&a.unpaired!==fans.planes.adjustment.unpaired||
       a.shiftMm?.length!==3||!a.shiftMm.every((m,i)=>Number.isFinite(m)&&m>=0&&(!i||m>=a.shiftMm[i-1]))||
       JSON.stringify(base.blend)!==JSON.stringify(entry.blend)))
      throw Error('Invalid steep surface adjustment')
    for(const side of ['left','right']){
      const r=entry?.underarms?.[side],ref=base.underarms[side]
      if(!r||!['pairs','count','repeated'].every(k=>count(r[k])&&r[k]>0&&r[k]===ref[k])||
          !count(r.large)||!count(r.kept)||r.kept>r.repeated||r.large>r.pairs||r.repeated>r.pairs||
          !Number.isFinite(r.p99)||!count(r.unpaired?.count)||!r.unpaired.count||
          r.unpaired.count!==ref.unpaired.count||r.unpaired.count>r.count||
          ![r.normal,r.torso,r.unpaired].every(v=>count(v?.within)&&v.within<=(v.count??r.count)&&
            degrees(v.median)&&degrees(v.p95)&&v.median<=v.p95))
        throw Error('Invalid underarm comparison')
    }
  }
}

function checkRim(p,count){
  const fans=p.fans,{profile,controls,crossings}=fans.tangent.rim
  const curve=v=>v?.length===49&&v.every(x=>Number.isFinite(x)&&Math.abs(x)<=180)
  if(!['Left','Right'].includes(profile?.region)||profile.step!==(profile.region==='Left'?1:-1)||
     !curve(profile.depth)||!curve(profile.normal)||profile.origin?.length!==2||
     !profile.origin.every((v,k)=>count(v)&&v<p.grid[k])||
     profile.origin[0]<24||profile.origin[0]>=p.grid[0]-24||
     !crossings?.[profile.region]?.active||!Object.values(fans).every(r=>curve(r.transect)))
    throw Error('Missing cover profile')
  for(const name of ['Left','Right']){
    const r=crossings[name]
    if(!count(r?.flagged)||!count(r.total)||!r.total||r.flagged>r.total||r.active!==(2*r.flagged>r.total)||
       !['normal','original','mean','short'].every(k=>Number.isFinite(controls?.[k]?.[name]?.excess)))
      throw Error('Missing sweep of the cover edge')
  }
  for(const name of ['radial','chord']){
    const a=fans[name]?.adjustment
    if(!count(a?.selected)||!count(a.changed)||!a.changed||a.changed>a.selected||
       a.selected>p.geometry.tangent.vertices||a.shiftMm?.length!==3||
       !a.shiftMm.every((v,i)=>Number.isFinite(v)&&v>=0&&(!i||v>=a.shiftMm[i-1]))||
       JSON.stringify(fans[name].blend)!==JSON.stringify(fans.tangent.blend))
      throw Error('Unexpected change outside the colour correction')
  }
}

function checkTransfer(p,name,count){
  const f=p.fans[name],base=p.fans.corner
  if(['tangent','linear'].includes(name)&&(!count(f?.changed)||!f.changed||
      f.changed>p.geometry.corner.vertices||p.geometry[name].vertices!==p.geometry.corner.vertices||
      JSON.stringify(f.dense)!==JSON.stringify(base.dense)))
    throw Error('A detail adjustment changed the body grid')
  for(const key of ['head','hand0','hand1','foot0','foot1']){
    for(const field of ['quiet','repeated','transition',...(key==='head'?['nose']:[])]){
      const g=f?.blend?.[key]?.[field]
      if(!count(g?.count)||!g.count||g.count!==base.blend?.[key]?.[field]?.count||
         !count(g.seen)||g.seen>g.count||
          (['quiet','repeated'].includes(field)?
            !count(g.within2)||g.within2>g.seen:
            !count(g.large)||g.large>g.seen||!count(g.slight)||g.slight>g.seen||!Number.isFinite(g.p99)))
        throw Error('Invalid comparison of secondary folds')
    }
  }
}

function checkJaw({jaw,balance,choice,sensors}){
  const atMost=(v,n)=>Number.isSafeInteger(v)&&v>=0&&v<=n
  const base=jaw.methods?.paired
  if(!balance||!base||choice!=='follow'||!digest(jaw.report)||jaw.radius!==10||
     jaw.nativePixels!==sensors.size[0]*sensors.size[1]||jaw.point?.length!==2||
     !jaw.point.every(x=>Number.isFinite(x)&&Math.abs(x)<.5)||!base.points||!base.raw?.count||
     Object.keys(jaw.methods).length!==4)throw Error('Missing jaw checks')
  for(const key of ['paired','continuous','strip','follow']){
    const r=jaw.methods[key]
    if(!r||!balance[key]||balance[key].mesh!==r.mesh||r.nativeChanges!==0||r.outsideChanges!==0||
       r.points!==base.points||!atMost(r.points,balance[key].valid)||r.extended?.points!==base.extended?.points||
       !atMost(r.points,r.extended?.points)||!atMost(r.extended?.points,balance[key].valid)||
       ![r,r.extended].every(v=>['normal','depth','depthOver5','angleOver25'].every(k=>atMost(v[k],v.points))&&
         atMost(v.both,Math.min(v.normal,v.depth))&&v.both>=v.normal+v.depth-v.points)||
       ![r.raw,r.aligned].every(v=>v?.count===base.raw.count&&atMost(v.within5,v.count))||
       (['strip','follow'].includes(key)&&(!r.inferred||r.tangentDegrees?.length!==3||
         !r.tangentDegrees.every(v=>Number.isFinite(v)&&v>=0&&v<=180)||!(r.gapMm?.[0]>0))))
      throw Error('Invalid jaw comparison')
  }
}

function checkTracks({tracks,choice,methods,balance}){
  const keys=['onereading','rangeonly','directiononly','tightonly','sides']
  if(!digest(tracks.original)||choice!=='sides'||JSON.stringify(keys)!==JSON.stringify(tracks.controls))
    throw Error('Missing independent front controls')
  for(const key of keys){
    const row=tracks.errors?.[key],sample=balance?.[key]
    if(!sample||!methods[key]||sample.mesh!==row?.mesh||row.parts?.all?.count!==sample.valid-sample.measuredMissing)
      throw Error('Different independent front')
    for(const name of ['all','hand0','hand1','head','foot0','foot1']){
      const r=row.parts[name]
      if(!Number.isSafeInteger(r?.count)||r.count<1||r.count>row.parts.all.count||
        !['originalMm','repeatMm','normalDeg'].every(id=>r[id]?.length===3&&
          r[id].every((v,i)=>Number.isFinite(v)&&v>=0&&(!i||v>=r[id][i-1]))))
        throw Error('Invalid independent front errors')
    }
  }
}

function checkBalance(front){
  const {order,methods,balance,wider,relief,edges}=front
  if(!wider||!relief||!edges||Object.keys(balance).length!==order.length)
    throw Error('Missing range checks')
  for(const name of order){
    const t=methods[name],r=balance[name],h=relief.methods[name].height
    const bands=counts=>Array.isArray(counts)&&counts.length===3&&
      counts.every((n,i)=>Number.isSafeInteger(n)&&n>=0&&n<=r.valid&&(!i||n>=counts[i-1]))
    const joint=(a,b,c)=>bands(c)&&c.every((n,i)=>n<=Math.min(a[i],b[i])&&n>=a[i]+b[i]-r.valid)
    if(front.pairs){
      const p=front.pairs.methods?.[name]
      const max=r.valid-r.measuredMissing
      if(p?.build!==t.build||p.mesh!==r.mesh||p.valid!==r.valid||p.covered!==max||
         !/^([a-f0-9]{64})\.png$/.test(p.image)||!joint(t.depth,r.offset,t.pair)||
         !bands(p.conflicts?.slice().reverse())||JSON.stringify(p.pair)!==JSON.stringify(t.pair)||
         p.pair.some((n,i)=>n+p.conflicts[i]>max||n<r.allThree[i]))
        throw Error('Different results for the two depths')
      if(front.pairs.fans){
        const f=front.pairs.fans[name]
        if(f?.build!==t.build||f.mesh!==r.mesh||!/^([a-f0-9]{64})\.png$/.test(f.image)||
           ![f.any,f.all,f.every,f.some].every(bands)||JSON.stringify(t.fan)!==JSON.stringify(f.all)||
           !joint(t.depth,f.all,f.joint)||!joint(r.offset,t.normal,f.repeat)||!joint(f.joint,r.offset,f.three)||
           f.all.some((n,i)=>n>t.normal[i]||f.any[i]<t.normal[i]||f.any[i]>max||f.every[i]>f.some[i]||
             f.some[i]>f.active||f.three[i]>r.allThree[i]))
          throw Error('Invalid adjacent triangle scores')
      }
    }
    if(r?.build!==t.build||r.mesh!==wider[name].mesh||r.valid!==t.valid||
       (r.measuredMissing??0)!==h.missing||(r.outlineMissing??0)!==(t.first?.missing??0)||
       h.missing>(r.outlineMissing??0)||
       ['depth','normal','both'].some(k=>JSON.stringify(r[k])!==JSON.stringify(t[k]))||
       !joint(t.depth,t.normal,t.both)||!bands(r.offset)||!joint(t.both,r.offset,r.allThree)||
       r.offset[0]!==h.offset.within1||[r.offset,r.normal,r.depth].some(a=>a[2]>r.valid-h.missing)||
       !Number.isFinite(r.worstMm)||r.worstMm<0||
       r.worstXY?.length!==2||!r.worstXY.every((v,i)=>Number.isSafeInteger(v)&&v>=0&&v<edges.grid[i]))
      throw Error('Invalid simultaneous agreement')
  }
}

function checkEdges({edges,order,methods,sensors}){
  const {models,observed,views,source,grid}=edges
  const names=Object.keys(views)
  const expected=Object.hasOwn(views,'Upper')?['Upper','Waist','Lower']:['Left','Right','Waist','Lower']
  if(!digest(source)||sensors&&sensors.source!==source||grid?.length!==2||
     !grid.every(n=>Number.isSafeInteger(n)&&n>0)||names.length!==expected.length||
     !expected.every(k=>names.includes(k))||Object.keys(models).length!==order.length)
    throw Error('Invalid cover check')
  const valid=t=>t===null||Number.isSafeInteger(t?.count)&&t.count>=30&&
    [t.turn?.edge,t.turn?.nearby].every(n=>Number.isFinite(n)&&n>=0&&n<=180)&&
    Number.isFinite(t.turn?.excess)&&Math.abs(t.turn.excess)<=180
  for(const name of names){
    const {x,y,z}=views[name]
    if(![x,y,z].every(Number.isFinite)||Math.max(Math.abs(x),Math.abs(y))>.5||z<1||z>10||
       !valid(observed[name]))throw Error('Missing cover measurement')
    for(const run of order){
      const m=models[run],test=m?.readings?.[name]
      if(m?.build!==methods[run].build||!valid(test)||test?.count!==observed[name]?.count||
         !/^[0-9a-f]{64}\.glb$/.test(m.mesh))throw Error('Mismatched cover measurement')
    }
  }
}

export function coverView(front,part){
  const point=front.edges?.views?.[part]
  if(!point||!Object.hasOwn(front.edges.views,part))throw Error('Missing cover region')
  return {page:'sculpt',before:false,versus:'',mode:'clay',source:'source',light:35,
    region:'torso',x:point.x,y:point.y,z:point.z,yaw:0,pitch:0,mx:null,my:null,cause:'',note:'',
    changes:false,err:'',crop:false,conflict:false,raw:false,panel:'',pin:false}
}

function checkOptics({order,optics:o,methods,relief,balance}){
  const c=o.camera
  if(o.slopeFit){
    const f=o.slopeFit
    if(!Number.isFinite(o.factor)||o.factor<=0||o.factor>1||!Number.isFinite(f.inverse)||
        !(f.inverse>0)||Math.abs(c?.inverse_distance-f.inverse)>1e-7||
        !Number.isSafeInteger(f.training)||f.training!==o.training||f.training<32||
        ![f.provisional,f.full].every(n=>Number.isSafeInteger(n)&&n>=0&&n<=methods.previous.valid)||
        !['head','feet','hands','toes','trunk'].every(k=>{
          const row=f.parts?.[k]
          return Number.isFinite(row?.inverse)&&Number.isSafeInteger(row?.count)&&row.count>=32&&row.count<=f.training
        }))throw Error('Invalid focal constraint')
  }else if(![.5,1].includes(o.factor))throw Error('Unknown perspective fraction')
  if(!digest(o.parallelReport)||o.parallelMethod!=='fingers'||
     !methods.body||!methods.narrow||!methods.detail||!balance||!relief||
     !(o.focal>0)||!Number.isFinite(o.focal)||!Number.isFinite(c?.scale)||!(c.scale>0)||
     !Number.isFinite(c.inverse_distance)||Math.abs(o.factor*c.scale/o.focal-c.inverse_distance)>1e-7||
     c.center?.length!==2||!c.center.every(Number.isFinite)||
     ![o.parallelPx,o.pinholePx].every(x=>x?.length===2&&x.every(y=>Number.isFinite(y)&&y>=0))||
     !Number.isSafeInteger(o.held)||o.held<1||Object.keys(o.charts??{}).length!==order.length)
    throw Error('Invalid alternative front camera')
  for(const part of ['all','toes']){
    const q=o.slopes?.[part]
    if(!Number.isSafeInteger(q?.count)||q.count<1||q.count>o.held||
       ![q.parallel,q.candidate].every(a=>Number.isFinite(a)&&a>=0&&a<=180))
      throw Error('Missing camera slope check')
  }
  for(const name of order){
    const a=o.charts[name],r=balance[name]
    if(!a||!r||!digest(a.fitted)||!digest(a.intended)||a.valid!==methods[name].valid-r.measuredMissing||
       !Number.isFinite(a.maxUm)||a.maxUm<0||a.maxUm>2||!Number.isSafeInteger(a.changed)||
       a.changed<0||a.changed>a.front)throw Error('Missing projection check')
  }
}

function checkRelief({order,methods,wider,relief,sensors,choice,contradictions,balance,optics}){
  const count=(n,max)=>Number.isSafeInteger(n)&&n>=0&&n<=max
  const n=relief.selectedXY?.length
  if(!wider||!n||!count(n,relief.proposed)||relief.image!==sensors.source||
     !digest(relief.report)||(!optics&&(!methods.confirm||(!balance&&choice!=='confirm')||!methods.locally||!methods.joint))||
     Object.keys(relief.methods??{}).length!==order.length||
     sensors.size?.length!==2||!sensors.size.every(x=>Number.isSafeInteger(x)&&x>0))
    throw Error('Invalid front probe source')
  const [w,h]=sensors.size
  const [a,b,c,d]=relief.box??[],[x,y]=relief.lids?.leftLower??[]
  if(!count(c,w)||!count(d,h)||!count(a,c-1)||!count(b,d-1)||!count(x,w-1)||!count(y,h-1)||
     !relief.selectedXY.every(([u,v])=>count(u,767)&&count(v,1023)))
    throw Error('Invalid probe coordinates')
  for(const name of order){
    const r=relief.methods[name],m=methods[name],p=r?.spots?.centre,e=r?.eyes?.leftLower
    if(r?.build!==m.build||r.mesh!==wider[name].mesh||p?.n!==n||!count(p.negative,n)||
       !Number.isFinite(p.median)||!Number.isFinite(e?.degrees)||e.degrees<0||e.degrees>180||
       r.height?.valid!==m.valid||r.height.original?.within1!==m.depth[0]||
       !count(r.height.missing,m.valid)||!count(r.height.offset?.within1,m.valid-r.height.missing))
      throw Error('Mismatched surface probes')
  }
  for(const r of [contradictions?.[1],relief.offsetChecks?.[1]]){
    if(r?.marginMm!==1||r.threshold!==5||r.valid!==methods.previous.valid||
       !count(r.inside,r.valid)||!count(r.incompatible,r.inside)||r.inside!==contradictions[1].inside)
      throw Error('Mismatched conflict controls')
  }
}

// Keep the focus on the same photo pixels irrespective of the incoming camera or mark.
// These are ordinary camera states. A shared link needs no transient tour
// index, and the same controls still work after an orbit, pan or mark.
export function frontStops(front){
  const [col,row]=front.balance[front.choice].worstXY
  const [w,h]=front.edges.grid
  const x=(col+.5)/w-.5,y=(row+.5)/h-.5
  const start={...probeView(front,'lid'),light:10,region:'',x:0,y:0,z:1,before:false,versus:'',band:0}
  const entries=[
    ['whole','Whole front','Photo and clay','Check the silhouette and gaps between limbs',{}],
    ['head','Face','Before and after','Whole-frame fit on the left, detailed front on the right',
      {region:'head',x:.001776,y:-.394886,z:6.5,before:true,versus:'body'}],
    ['lid','Eyelid','Close-up normals','Compare the predicted fold with the direction of the surface',
      {...probeView(front,'lid'),before:false,versus:'',mode:'normal',source:'normal',crop:true,
       aligned:!!front.pairs?.fans?.[front.choice]?.crops}],
    ['jaw','Chin','Open edge','Check the join below the jaw. The underside is inferred',
      {region:'head',x:.001776,y:-.341,z:11,light:45}],
    ['hand','Fingers','Gaps and folds','Check the spaces between fingers and the contour at contact',
      {region:'hand1',x:.3974,y:-.09,z:7,light:40}],
    ['foot','Toes','Ground contact','Check the small toes and the disputed floor boundary',
      {region:'foot0',x:.191,y:.43,z:8.5,light:-40}],
    ['edge','Cover edge','Colour and relief','Check how much of the colour boundary appears as relief',
      {region:'torso',x:-.0861437,y:-.2021017,z:8.07,light:55}],
    ['error','Worst depth','Two estimates','Red marks incompatible depths. Gold marks a miss with overlapping intervals',
      {region:y<-.3?'head':'',x,y,z:22,source:'depth',mode:'errors',err:'pair'}],
  ]
  return entries.map(([id,label,short,note,view])=>({id,label,short,note,view:{...start,...view}}))
}

export function shownStop(stops,state){
  if(!state.region||state.z<=1.05)return stops[0]
  if(state.region.startsWith('hand'))return stops.find(t=>t.id==='hand')
  if(state.region.startsWith('foot'))return stops.find(t=>t.id==='foot')
  if(state.region==='torso')return stops.find(t=>t.id==='edge')
  if(state.z<9)return stops.find(t=>t.id==='head')
  const near=stops.filter(t=>t.view.region===state.region)
  const distance=t=>Math.hypot(t.view.x-state.x,t.view.y-state.y)
  const target=near.sort((a,b)=>distance(a)-distance(b))[0]
  // The head crop also contains ears and the full crown. Only identify
  // a specific probe if the view is near its actual saved location.
  if(target&&state.region==='head'&&(distance(target)>.023||target.id==='error'&&!state.err))
    return stops.find(t=>t.id==='head')
  return target||stops[0]
}

export function probeView(front,part){
  const {relief,sensors:{size:[w,h]}}=front
  let x,y,z,versus
  if(part==='jaw'&&front.jaw){
    return {run:front.choice,page:'sculpt',before:true,versus:'paired',mode:'clay',source:'source',light:35,
      region:'head',x:front.jaw.point[0],y:front.jaw.point[1],z:13,yaw:0,pitch:0,mx:null,my:null,cause:'',note:'',
      changes:false,err:'',crop:false,conflict:false,raw:false,panel:'',pin:false}
  }
  if(part==='forehead'){
    const [a,b,c,d]=relief.box
    const mean=i=>relief.selectedXY.reduce((s,p)=>s+p[i]+.5,0)/relief.selectedXY.length
    x=a+mean(0)*(c-a)/768
    y=b+mean(1)*(d-b)/1024
    z=19
    versus=front.optics?'detail':'locally'
  }else if(part==='lid'){
    ;[x,y]=relief.lids.leftLower
    z=23
    versus=front.optics?'body':'joint'
  }else throw Error('Missing probe')
  return {run:front.choice,page:'sculpt',before:true,versus,mode:'clay',source:'source',light:35,
    region:'head',x:x/w-.5,y:y/h-.5,z,yaw:0,pitch:0,mx:null,my:null,cause:'',note:'',
    changes:false,err:'',crop:false,conflict:false,raw:false,panel:'',pin:false}
}

function checkSensors({order,items,source,size,residual}){
  if(!digest(source)||!Array.isArray(order)||!order.length||!items||
     order.length!==Object.keys(items).length||new Set(order).size!==order.length)
    throw Error('Missing front map set')
  for(const key of order){
    const item=items[key]
    if(!/^[a-z][a-z0-9-]*$/.test(key)||!Object.hasOwn(items,key)||!item?.label)
      throw Error('Invalid front map')
    const fields=item.windows?Object.entries(item.windows):[['',item]]
    if(item.windows&&(!Array.isArray(size)||size.length!==2||
       !size.every(v=>Number.isSafeInteger(v)&&v>0)||!item.windows.head))
      throw Error('Missing window placement')
    for(const [region,r] of fields){
      if(item.windows){
        if(!Object.hasOwn(crops,region)||!Array.isArray(r?.box)||r.box.length!==4||
           !r.box.every(Number.isSafeInteger))throw Error('Missing window placement')
        const [x,y,w,h]=r.box
        if(x<0||y<0||w<1||h<1||x+w>size[0]||y+h>size[1]||w*r.height!==h*r.width||
           !r.images?.normal)throw Error('Invalid window bounds')
      }
      if(!r||
       ![r.width,r.height].every(n=>Number.isSafeInteger(n)&&n>0&&n<=16384)||
       !item.windows&&Math.abs(r.width*1.5-r.height)>1||!r.images?.depth||
       (residual?!r.images.normal||item.windows||r.images.slope:!r.images.slope)||
       Object.entries(r.images).some(([kind,file])=>!['depth','normal','slope'].includes(kind)||
          !/^[a-f0-9]{64}\.png$/.test(file)))throw Error('Invalid front map')
    }
  }
}

export function selectedMap(series,key,region){
  if(!key)return null
  const row=series.items[key]
  if(!row?.windows)return row
  const crop=row.windows[region]
  if(!crop)throw Error('Choose a matching window')
  return {...row,...crop}
}

export function matchedFront(row,other){
  if(!row||!other||row.calibration!==other.calibration||row.registration!==other.registration||
     row.span!==other.span||JSON.stringify(row.inputs)!==JSON.stringify(other.inputs)||
     JSON.stringify(row.frames)!==JSON.stringify(other.frames))
    throw Error('Mismatched front comparisons')
  return row
}

export function checkRecord(flow,index,row,anchor){
  const {stages,count,native}=flow
  const step=stages[index-1],s=row.sequence
  if(!s||!step||s.index!==index||s.total!==count||s.reference!==native||
     row.parent!==step.parent||step.here.triangles!==row.stats.topology.triangles||
     row.diagnostic.stage.view!==step.name||!digest(s.family)||!Array.isArray(s.control)||
     row.frames.length!==count+s.control.length||!row.glb?.match(/^[0-9a-f]{64}\.glb$/))
    throw Error('This export does not belong to the requested step')
  const optics=flow.front?.optics
  if(optics&&(JSON.stringify(optics.camera)!==JSON.stringify(row.frames[0].camera)||
      JSON.stringify(optics.charts[flow.run])!==JSON.stringify(row.diagnostic.chart)))
    throw Error('The saved projection or camera changed')
  const wider=flow.front?.wider??flow.front?.consistency
  if(wider&&wider[flow.run].mesh!==row.glb)
    throw Error('Window checks use a different mesh')
  const edges=flow.front?.edges
  if(edges&&(edges.models[flow.run].mesh!==row.glb||edges.source!==row.inputs[step.job]))
    throw Error('Cover checks use a different capture or export')
  if(flow.front&&(s.profile!==flow.run||s.control.length||row.stats.topology.components!==1||
     !row.stats.topology.boundaryEdges||row.stats.topology.nonmanifoldEdges||
     row.stats.views.Front?.iou!==flow.front.methods[flow.run].outline))
    throw Error('Expected the named, open front trial')
  const seen=new Set()
  row.frames.forEach((f,i)=>{
    const sha=row.inputs[f.job]
    if(!digest(sha)||seen.has(sha)||f.name!==(i<count?stages[i].name:s.control[i-count])||
       (i<count&&f.job!==stages[i].job)||f.used!==(i<index)||!row.stats.views[f.name])
      throw Error('The saved steps and camera list disagree')
    seen.add(sha)
  })
  if(flow.front&&anchor)matchedFront(row,anchor)
  if(anchor&&!flow.front&&(s.family!==anchor.sequence.family||anchor.calibration!==row.calibration||
     anchor.registration!==row.registration||anchor.span!==row.span||
     row.frames.length!==anchor.frames.length||row.frames.some((f,i)=>{
       const g=anchor.frames[i]
       return f.name!==g.name||f.job!==g.job||row.inputs[f.job]!==anchor.inputs[g.job]||
         ['camera','images','shape'].some(k=>JSON.stringify(f[k])!==JSON.stringify(g[k]))
     })))throw Error('Cannot compare steps with different cameras')
  return row
}

export function nativeFrame(native,row,i,audit){
  const f=row.frames[i],sha=row.inputs[f.job]
  if(!digest(sha))throw Error('Missing original photograph')
  const held=i>=row.sequence.total
  const photo=held?Object.values(audit?.frames||{}).find(p=>p.job===f.job&&p.source===sha):native.frames[f.name]
  if(held&&!photo&&!audit)return {source:sha}
  if(!photo||photo.job!==f.job||photo.source!==sha||photo.images.colour!==sha+'.png'||
    photo.size[0]*f.shape[0]!==photo.size[1]*f.shape[1]||
    photo.crop.some((v,j)=>v!==[0,0,...photo.size][j]))throw Error('The native image is not the full registered frame')
  return photo
}

// Each band uses the same valid domain, including misses. Reject swapped
// cameras and rounded display scores before painting a diagnostic.
export function qualityRecord(q,walk,flow,stage,row,view){
  const f=row.frames[view],n=row.stats.views[f.name]
  const r=q?.steps?.[stage.build]?.[f.name]
  if(q?.schema!==1||q.report!==(flow.front?.archive||walk)||q.run!==(stage.method||flow.run)||
     JSON.stringify(q.depthMm)!=='[1,5,20]'||JSON.stringify(q.normalDeg)!=='[5,10,25]'||
     !r?.image?.match(/^[0-9a-f]{64}\.png$/)||!Number.isInteger(r.valid)||r.valid<=0)
    throw Error('Missing matching quality audit')
  if(flow.front){
    const t=flow.front.methods[stage.method]
    if(flow.front.pairs){
      const p=flow.front.pairs.methods[stage.method]
      if(r.pairImage!==p.image||JSON.stringify(r.pair)!==JSON.stringify(p.pair)||
         JSON.stringify(r.repeat)!==JSON.stringify(flow.front.balance[stage.method].offset)||
         JSON.stringify(r.conflicts)!==JSON.stringify(p.conflicts))
        throw Error('Different depth pair in the audit')
      if(flow.front.pairs.fans){
        const f=flow.front.pairs.fans[stage.method]
        if(r.fanImage!==f.image||JSON.stringify(r.fan)!==JSON.stringify(f.all)||
           JSON.stringify(r.anyCorner)!==JSON.stringify(f.any))
          throw Error('Different adjacent triangle study')
        if(f.directions){
          const q=r.directions
          if(!q||['image','available','held','resolved','confirmed'].some(k=>
             JSON.stringify(q[k])!==JSON.stringify(f.directions[k])))
            throw Error('Different crop comparison on these rays')
        }
      }
    }
    if(t.build!==stage.build||t.valid!==r.valid||JSON.stringify(q.first)!==JSON.stringify(t.first)||
       ['normal','depth',...(flow.front.balance?['both']:[])].some(k=>JSON.stringify(r[k])!==JSON.stringify(t[k])))
      throw Error('Disagreement between front table and original audit')
  }
  for(const [field,metric] of [['depth',n.depth],['normal',n.angle]]){
    const counts=r[field]
    if(metric.valid!==r.valid||counts?.length!==3||counts[2]!==metric.agreeing||
       counts.some((v,i)=>!Number.isInteger(v)||v<0||v>metric.covered||i&&v<counts[i-1]))
      throw Error('Wrong '+field+' audit for '+f.name)
  }
  return flow.front?.pairs?{...r,allThree:flow.front.balance[stage.method].allThree}:r
}

export function detailScore(q,stage,region){
  const r=q?.detail?.[stage?.build]?.[region]
  if(!r)return null
  const count=k=>Number.isSafeInteger(r[k])&&r[k]>=0&&r[k]<=r.valid
  if(!['valid','missing','whole','crop','both','conflict'].every(count)||
      !r.image?.match(/^[0-9a-f]{64}\.png$/)||r.box?.length!==4||!r.box.every(Number.isInteger)||
      r.valid>768*1024||r.both>Math.min(r.whole,r.crop,r.valid-r.conflict)||
      r.whole+r.crop-r.both>r.valid-r.missing)throw Error('Invalid common-window score')
  return r.valid?r:null
}

export function parseWalk(query,flow,checks){
  const p=new URLSearchParams(query)
  const {count,run}=flow
  const walk=p.get('walk')
  if(!digest(walk)||p.has('a')||p.has('b')||p.has('subject')||(p.get('run')||'ten')!==run)
    throw Error('Incompatible review link')
  const state=readView(p)
  const page=choice(p,'page',pages,'sculpt')
  const held=page==='checks'
  if(p.has('pivot')){
    const parts=p.get('pivot').split(',')
    if(page==='inputs'||!(state.yaw||state.pitch)||parts.length!==3||
       !parts.every(part=>part.trim()&&Number.isFinite(Number(part))&&Math.abs(Number(part))<=10000))
      throw Error('A close-up orbit requires three finite coordinates and a rotated view')
    state.pivot=parts.map(Number)
  }
  const step=whole(p,'step',count,held?count:1)
  // Early front marks also set the multi-camera pin. Recover those links
  // while keeping the single-camera review fixed at view zero.
  const legacyMark=flow.front&&state.mx!=null&&page==='sculpt'
  const pin=choice(p,'pin',['0','1'],'0')==='1'&&!legacyMark
  const before=choice(p,'before',['0','1'],'0')==='1'
  const trial=!!flow.front?.nativeMaps?.inspection?.trial&&flow.front.choice===run
  const versus=choice(p,'versus',['',...flow.front?.order||[],...trial?['contour']:[]],'')
  if(versus==='contour'&&state.mode==='errors')throw Error('Use the original mesh for error maps')
  if(versus&&(!before||!flow.front||versus===run||page!=='sculpt'))
    throw Error('Choose a different front trial on the left')
  const changes=choice(p,'changes',['0','1'],'0')==='1'
  const sensor=choice(p,'sensor',['',...flow.front?.sensors?.order||[]],'')
  const peer=choice(p,'peer',['','depth','normal','slope','target'],'')
  const against=choice(p,'against',['',...flow.front?.sensors?.order||[]],'')
  const region=choice(p,'region',['','feet',...Object.keys(crops)],'')
  const kinds=sensor?Object.keys(selectedMap(flow.front.sensors,sensor,region).images):['depth','normal','mask']
  const left=against?Object.keys(selectedMap(flow.front.sensors,against,region).images):kinds
  const field=p.get('field')==='source'?'depth':choice(p,'field',kinds,'depth')
  const raw=choice(p,'raw',['0','1'],'0')==='1'
  if(sensor&&(page!=='inputs'||raw||p.get('crop')==='1')||
     against&&(!peer||peer==='target')||
     peer&&(!sensor||peer!=='target'&&!left.includes(peer)))throw Error('Incompatible map comparison')
  const crop=choice(p,'crop',['0','1'],'0')==='1'
  const aligned=choice(p,'aligned',['0','1'],'0')==='1'
  if(aligned&&(!crop||before||page!=='sculpt'||state.source!=='normal'||!flow.front?.pairs?.fans?.[run]?.crops?.[region]))
    throw Error('A rotated normal needs a matching sculpt and crop')
  const feed=p.get('feed')
  const masked=choice(p,'masked',['0','1'],'0')==='1'
  const backdrop=choice(p,'backdrop',['0','1'],'0')==='1'
  const additions=trial&&flow.front.nativeMaps.inspection.trial.changes
  const edge=choice(p,'edge',['','photo','previous','sculpt',...trial?['contour']:[],...additions?['difference']:[]],'')
  const scored=choice(p,'scored',['0','1'],'0')==='1'
  const independent=!!flow.front?.nativeMaps?.inputs
  // Older References links showed registered scores or a historical preview.
  // Never reinterpret those pixels when installing the native map browser.
  const ref=choice(p,'ref',['','photo','original'],'')
  if(ref&&(page!=='inputs'||!independent||!flow.front.nativeMaps.outline||flow.front.choice!==run||
      !flow.front.nativeMaps.items[crop?region:'frame']||raw||sensor||p.get('conflict')==='1'||
      field==='mask'&&ref!=='photo'))throw Error('Choose a native reference and matching photo')
  if(feed&&(masked||backdrop||edge&&!independent||scored||aligned||run!==flow.front?.choice||
     !inputLayer(flow.front?.nativeMaps,{feed,crop,page,before,region,source:state.source})))
    throw Error('Choose a matching sculpt input and camera')
  if(scored&&(masked||backdrop||edge&&!independent||!flow.front?.nativeMaps?.items?.[crop?region:'frame']?.scoreMask||
     flow.front.choice!==run||page!=='sculpt'||before||!['normal','depth'].includes(state.source)))
    throw Error('Scored samples need the matching prediction')
  if(edge&&(!flow.front?.nativeMaps?.inspection||flow.front.choice!==run||page!=='sculpt'||before||
     !['source','normal','depth'].includes(state.source)||!independent&&(masked||backdrop)))
    throw Error('Edge check needs the matching photo or prediction')
  if(masked&&backdrop)throw Error('Choose a single map preview')
  if((masked||backdrop)&&(!flow.front?.nativeMaps||flow.front.choice!==run||page!=='sculpt'||before||!['normal','depth'].includes(state.source)))
    throw Error('A source mask needs the matching front prediction')
  const split=p.has('split')?Number(p.get('split')):null
  if(split!==null&&(!Number.isInteger(split)||String(split)!==p.get('split')||split<0||split>100||
     !flow.front?.nativeMaps?.inputs?.comparison||flow.front.choice!==run||page!=='sculpt'||before||
     backdrop||edge||masked||!['normal','depth'].includes(state.source)))throw Error('Compare a processed map to its original')
  const err=choice(p,'err',['','depth','normal',...(flow.front?.balance?['both']:[]),...(flow.front?.pairs?['pair','allThree']:[]),...(flow.front?.pairs?.fans?['fan']:[])],'')
  const band=Number(choice(p,'band',['0','1','2'],'2'))
  const panel=choice(p,'panel',['','quality','details','section'],'')
  const surface=choice(p,'surface',['0','1'],'0')==='1'
  if(surface&&(panel!=='details'||!flow.front?.nativeMaps?.inputs||page!=='sculpt'||before||
     state.yaw||state.pitch||state.mx==null||flow.front.choice!==run))
    throw Error('A sculpt reading needs a mark in the front camera')
  const weights=choice(p,'weights',['0','1'],'0')==='1'
  if(weights&&(panel!=='details'||!flow.front?.nativeMaps?.inputs?.trace||page!=='sculpt'||
     before||state.yaw||state.pitch||flow.front.choice!==run))throw Error('Source weights need the measured front')
  const cuts=['frame-x','frame-y','crop-x','crop-y']
  if(flow.front?.sections?.offsets)cuts.push('pairs-x','pairs-y')
  const cut=choice(p,'cut',['',...cuts.flatMap(k=>[k,k+'-fine',k+'-fold',k+'-broad'])],'')
  if(panel==='section'&&(!flow.front?.sections||flow.front.choice!==run||page!=='sculpt'||state.yaw||state.pitch)||
     cut&&panel!=='section')throw Error('Cross sections require the measured front camera')
  const qa=p.get('qa')||''
  if(flow.front&&(pin||qa&&qa!==flow.front.methods[run].quality))
    throw Error('Wrong camera or measurements for this front')
  const conflict=choice(p,'conflict',['0','1'],'0')==='1'
  if(conflict&&(!digest(qa)||page!=='inputs'||!crop||region==='torso'||field!=='normal'))
    throw Error('A conflict requires two matched normal estimates')
  if((err&&(state.mode!=='errors'||page==='inputs'||!digest(qa)))||
     (panel==='quality'&&page==='inputs')||(!err&&!panel&&!conflict&&p.has('qa'))||
      (!err&&panel!=='quality'&&p.has('band'))||qa&&!digest(qa))
    throw Error('Invalid quality link')
  const v=p.has('v')?state.v:held?count:pin?0:step-1
  if(crop&&(!Object.hasOwn(crops,region)||raw||held))throw Error('Choose a registered crop for this image')
  if(v>=count+checks||held!==(v>=count)||(!pin&&!held&&v!==step-1)||
    (page==='inputs'&&(before||changes||state.yaw||state.pitch))||
    (step===1&&(before&&(!flow.front||run==='previous')||changes))||
    (changes&&state.mode!=='clay'))throw Error('Invalid step, camera or display combination')
  return {...state,v,step,walk,run,page,pin,before,changes,field,raw,region,crop,err,band,panel,qa,conflict,
    ...(ref?{ref}:{}),...(split===null?{}:{split}),...(surface?{surface}:{}),...(weights?{weights}:{}),...(feed?{feed}:{}),...(cut?{cut}:{}),...(edge?{edge}:{}),...(scored?{scored}:{}),...(masked?{masked}:{}),...(backdrop?{backdrop}:{}),...(aligned?{aligned}:{}),...(sensor?{sensor}:{}),...(peer?{peer}:{}),...(against?{against}:{}),...(versus?{versus}:{})}
}

export function walkURL(s){
  const {page,run,pin,before,changes,field,raw,region,crop,err,band,panel,qa,conflict,...params}=s
  if(params.mx==null&&params.my==null)for(const k of ['mx','my','cause','note'])delete params[k]
  if(page!=='sculpt')params.page=page
  if(page!=='inputs'||!s.ref||s.sensor||s.raw||s.conflict)delete params.ref
  if(s.split==null||s.masked||s.backdrop||s.edge||before||page!=='sculpt'||!['normal','depth'].includes(s.source))delete params.split
  if(!s.feed||page!=='sculpt'||before||!['normal','depth'].includes(s.source))delete params.feed
  if(page==='inputs'||!(s.yaw||s.pitch))delete params.pivot
  if(s.aligned&&page==='sculpt'&&!before&&crop&&s.source==='normal')params.aligned=1
  else delete params.aligned
  if(!before||page!=='sculpt')delete params.versus
  if(s.masked&&page==='sculpt'&&!before&&['normal','depth'].includes(s.source))params.masked=1
  else delete params.masked
  if(s.backdrop&&!s.masked&&page==='sculpt'&&!before&&['normal','depth'].includes(s.source))params.backdrop=1
  else delete params.backdrop
  if(s.scored&&!s.masked&&!s.backdrop&&page==='sculpt'&&!before&&['normal','depth'].includes(s.source))params.scored=1
  else delete params.scored
  if(!s.edge||page!=='sculpt'||before||!['source','normal','depth'].includes(s.source))delete params.edge
  if(run!=='ten')params.run=run
  if(field!=='depth')params.field=field
  if(region)params.region=region
  if(panel)params.panel=panel
  if(s.weights&&panel==='details'&&page==='sculpt'&&!before&&!s.yaw&&!s.pitch)params.weights=1
  else delete params.weights
  if(s.surface&&s.mx!=null&&panel==='details'&&page==='sculpt'&&!before&&!s.yaw&&!s.pitch)params.surface=1
  else delete params.surface
  if(panel!=='section'||!s.cut)delete params.cut
  if(err)params.err=err
  if(conflict)params.conflict=1
  if((panel||err||conflict)&&qa)params.qa=qa
  if((panel==='quality'||err)&&band!=null&&band!==2)params.band=band
  for(const [k,v] of Object.entries({pin,before,changes,raw,crop}))if(v)params[k]=1
  if(s.v===0&&s.page!=='checks'&&s.step!==1)params.v='0'
  return serialize(params)
}

// The menu is limited to this exposure. Keep a photo mark and framing,
// but discard old orbit rays and any error package belonging to a trial.
export function studyView(s,option){
  if(!digest(option?.report)||!digest(option?.quality)||option.run===option.compare||
      ![option.run,option.compare].every(k=>typeof k==='string'&&/^[a-z][a-z0-9-]*$/.test(k)))
    throw Error('Invalid study comparison')
  const {against,sensor,peer,pivot,feed,...rest}=s
  const out={...rest,page:'sculpt',walk:option.report,run:option.run,versus:option.compare,
    step:1,v:0,qa:option.quality,mode:'clay',source:'source',field:'depth',panel:'quality',
    err:'',yaw:0,pitch:0,before:true,pin:false,changes:false,crop:false,raw:false,conflict:false}
  if(s.yaw||s.pitch)for(const k of ['mx','my','cause','note'])delete out[k]
  return out
}

export function fitView(s,v=s.v){
  const out={...s,v,z:1,x:0,y:0,yaw:0,pitch:0,region:'',crop:false}
  delete out.pivot
  if(v!==s.v||s.yaw||s.pitch)for(const k of ['mx','my','note','cause'])delete out[k]
  return out
}
// A raw prediction is a full-frame display supplied by the reference
// bank. A cropped field would stretch features onto the wrong pixels.
export function prediction(photo,field){
  if(!['depth','normal'].includes(field))throw Error('Missing prediction')
  const key=photo.images?.[field],rect=photo.placement?.[field]
  if(!key?.match(/^[0-9a-f]{64}\.png$/)||!photo.size||rect?.length!==4||
     rect.some((n,i)=>n!==[0,0,...photo.size][i]))throw Error('Missing full-frame '+field+' prediction')
  return key
}
export const crops={head:'head',torso:'torso',hand0:'hand',hand1:'other hand',foot0:'foot A',foot1:'foot B'}

// Each close-up comes from an integer window on this exact PNG. The
// prediction has its own depth scale. Display it alone in its true place.
export function cropRecord(photo,series,name,region,field){
  const item=region==='torso'?photo:series?.frames?.[name+' '+crops[region]]
  const channel=field==='normal'?'nearNormal':'nearDepth'
  const box=item?.placement?.[channel],key=item?.images?.[channel]
  if(!['depth','normal'].includes(field)||!item||item.job!==photo.job||item.source!==photo.source||
     item.maps!==photo.maps||!digest(photo.maps)||!key?.match(/^[0-9a-f]{64}\.png$/)||
     box?.length!==4||!box.every(Number.isInteger)||!item.size.every((v,i)=>v===photo.size[i]))
    throw Error('Missing matching '+region+' prediction')
  const [x,y,w,h]=box
  if(x<0||y<0||w<=0||h<=0||x+w>photo.size[0]||y+h>photo.size[1]||w*4!==h*3||
     region!=='torso'&&[x,y,x+w,y+h].some((v,i)=>v!==item.window?.box?.[i]))
    throw Error('The saved crop does not align with the original')
  return {key,box,stats:item.window}
}
export function cropPlacement(r,box,size){
  const [x,y,w,h]=box
  return {left:r.left+x*r.width/size[0],top:r.top+y*r.height/size[1],
    width:w*r.width/size[0],height:h*r.height/size[1]}
}

// h3_metrics.paint stores +X as red and uses 18 for the masked background.
// sculpt.job.frame_images and the GLB shader display -X as red. Match
// their convention in the viewer without resampling the original pixels.
export function displayPrediction(rgba){
  for(let i=0;i<rgba.length;i+=4){
    if(rgba[i]===18&&rgba[i+1]===18&&rgba[i+2]===18){
      rgba[i]=rgba[i+1]=rgba[i+2]=0
    }else rgba[i]=255-rgba[i]
  }
}
// The lock audit proves that each export begins with all earlier faces
// in their original order. Face numbers in Three.js are zero-based.
export function firstStep(stages,index,face){
  if(face==null)return null
  const step=stages[index-1]
  if(!step||!Number.isInteger(face)||face<0||face>=step.here.triangles)
    throw Error('The marked triangle is outside the saved step')
  return stages.find(s=>face<s.here.triangles)
}

export function traceCamera(s,index){
  if(s.mx==null||s.my==null||s.page==='inputs'||!Number.isInteger(index)||index<1||index>s.step)
    throw Error('Mark a visible surface first')
  return {...s,step:index,pin:s.page!=='checks',mode:'clay',changes:index>1,before:false,err:'',qa:'',band:2,panel:''}
}
export function pickStep(s,index){
  if(s.page==='inputs')return pickCamera(s,index-1)
  const out=s.pin||s.page==='checks'||index-1===s.v?{...s}:fitView(s,index-1)
  out.step=index
  if(index===1)Object.assign(out,{before:false,changes:false})
  return out
}
export function pickCamera(s,v,follow=false){
  const out=v===s.v?{...s}:fitView(s,v)
  if(s.page==='inputs')out.step=v+1
  out.pin=!follow&&s.page==='sculpt'
  return out
}
export function changePage(s,page,count){
  if(page===s.page)return {...s}
  let out={...s,page}
  if(page!=='inputs'){
    delete out.ref
    delete out.sensor
    delete out.peer
    delete out.against
    if(out.field==='slope')out.field='depth'
  }
  if(s.conflict)Object.assign(out,{conflict:false,qa:''})
  if(page==='checks'||s.page==='checks')out=pickCamera(out,page==='checks'?count:s.step-1,true)
  if(page==='inputs'){
    if(out.yaw||out.pitch)out=fitView(out)
    Object.assign(out,{before:false,changes:false,err:'',qa:'',band:2,panel:''})
  }
  return out
}

// All image gestures use normalised frame coordinates. Zooming on either
// side keeps the same material point under the pointer on both panels.
export function zoomAt(s,rect,w,h,x,y,zoom){
  const z=clamp(zoom,.25,40)
  return {...s,z,x:clamp(s.x+(1-s.z/z)*(x-w/2)/rect.width,-1,1),
    y:clamp(s.y+(1-s.z/z)*(y-h/2)/rect.height,-1,1)}
}
export function focusTargets(photo){
  if(!photo?.joints||!photo?.size)return []
  const [w,h]=photo.size
  const items=[]
  const group=(i,j)=>photo.joints.slice(i,j).filter(([x,y,c])=>
    c>.35&&x>=0&&x<w&&y>=0&&y<h)
  const focus=(id,label,p,amount)=>{
    if(!p.length)return
    const centre=k=>p.reduce((v,row)=>v+row[k],0)/p.length
    items.push({id,label,x:centre(0)/w-.5,y:centre(1)/h-.5,z:amount})
  }
  focus('head','Head',group(0,5),4.3)
  focus('torso','Torso',group(5,7).concat(group(9,11)),2.35)
  // Keep the joint group independent of the side of the screen it occupies.
  const palms=[group(21,42),group(42,63)].map((p,id)=>({p,id})).filter(t=>t.p.length>12)
  const meanX=({p})=>p.reduce((sum,row)=>sum+row[0],0)/p.length
  palms.sort((a,b)=>meanX(a)-meanX(b)).forEach(({p,id},i)=>
    focus('hand'+id,palms.length===1?'Hand':i?'Hand on right':'Hand on left',p,5.7))
  focus('feet','Feet',group(13,21),3.7)
  const feet=[[13,15,16,17],[14,18,19,20]].map((ids,id)=>({id,p:ids.flatMap(i=>group(i,i+1))})).filter(t=>t.p.length>2)
  feet.sort((a,b)=>meanX(a)-meanX(b)).forEach(({p,id},i)=>
    focus('foot'+id,feet.length===1?'Foot':i?'Foot on right':'Foot on left',p,5.1))
  return items
}

export function followRegion(s,region,photo){
  const t=focusTargets(photo).find(r=>r.id===region)
  if(!t)return fitView(s)
  return {...s,region,x:t.x,y:t.y,z:t.z}
}

// A location only frames the subject. Changing either pane is a separate action.
export function frontRegions(photo){
  const areas=focusTargets(photo).filter(r=>r.id!=='feet')
  return [{id:'',label:'Full body'},...areas.map(r=>({...r,
    label:r.label.replace(/(\w+) on (left|right)/,(_,part,side)=>
      (side==='left'?'Left ':'Right ')+part.toLowerCase()),
    title:r.label.includes(' on ')?r.label+' of image':r.label,
    z:r.id==='head'?5.8:r.z
  }))]
}

export function frameRegion(s,area){
  const out=fitView(s)
  if(area?.id){
    const {id:region,x,y,z}=area
    // When leaving the whole frame use the available native crop. Respect an
    // explicit full-frame prediction while moving between individual regions.
    const crop=!s.before&&(!s.region||s.crop)&&Object.hasOwn(crops,region)
    Object.assign(out,{region,x,y,z,crop,raw:false})
  }
  if(!out.crop)delete out.aligned
  return out
}

// Both pages use the same camera. A named close-up means the prediction
// made from that part of the photograph, never a zoom of the score image.
export function referenceView(s,items,field=null,scope='auto'){
  const local=!!s.region&&Object.hasOwn(items,s.region)
  if(scope==='local'&&!local)throw Error('Choose a region with a prediction')
  const crop=local&&(scope==='local'||scope==='auto')
  const out=changePage(s,'inputs',1)
  Object.assign(out,{field:field??(['depth','normal'].includes(s.source)?s.source:'normal'),
    crop,raw:false,conflict:false,panel:'',qa:'',ref:s.ref==='original'&&field!=='mask'?'original':'photo'})
  for(const key of ['sensor','peer','against','edge','split','feed','aligned','masked','backdrop','scored','cut','weights','surface'])delete out[key]
  // An orbit has no matching photographic ray. Re-centre at the front.
  if(!out.region)out.crop=false
  return out
}
