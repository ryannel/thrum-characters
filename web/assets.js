// Pin meshes and animated skin maps to a single published asset manifest.
// A URL revision separates browser caches. A digest also checks stale proxies
// and catches files that change while a new build is being installed.
export class AssetMismatch extends Error {}

// The scalp cards and beard load outside the face material pass. Share
// the unlit switch without replacing the alpha filter or moving the mesh.
export function inspectPigment(material,displayMode){
  if(!material||!displayMode)return
  const compile=material.onBeforeCompile,key=material.customProgramCacheKey()
  material.customProgramCacheKey=()=>key+'-pigment'
  material.onBeforeCompile=(shader,renderer)=>{
    compile.call(material,shader,renderer)
    shader.uniforms.inspectMode=displayMode
    shader.fragmentShader='uniform int inspectMode;\n'+shader.fragmentShader
      .replace('#include <colorspace_fragment>',`
        if(inspectMode==1)gl_FragColor.rgb=diffuseColor.rgb;
        #include <colorspace_fragment>`)
  }
}

export async function readAsset(path,file,resources,request=fetch){
  const revision=resources?.[file]
  if(resources&&!/^[0-9a-f]{64}$/.test(revision))throw new AssetMismatch('Missing revision for '+file)
  const url=path+file+(revision?'?rev='+revision:'')
  for(let i=0;i<2;i++){
    const response=await request(url,{cache:i?'reload':revision?'default':'no-cache'})
    if(!response.ok)throw Error('Could not load '+file+' ('+response.status+')')
    const bytes=await response.arrayBuffer()
    // Web Crypto is available on localhost and HTTPS. Plain HTTP on a LAN
    // still gets cache separation and the decoded layout checks below.
    if(!revision||!globalThis.crypto?.subtle)return bytes
    const digest=await crypto.subtle.digest('SHA-256',bytes)
    const actual=Array.from(new Uint8Array(digest),x=>x.toString(16).padStart(2,'0')).join('')
    if(actual===revision)return bytes
  }
  throw new AssetMismatch('Different build of '+file)
}

export async function readMap(loader,path,file,resources){
  const bytes=await readAsset(path,file,resources)
  const type=file.endsWith('.png')?'image/png':'image/jpeg'
  const url=URL.createObjectURL(new Blob([bytes],{type}))
  try{return await loader.loadAsync(url)}
  finally{URL.revokeObjectURL(url)}
}

export function checkLayouts(info,lips,strain,orbital){
  const tint=info.strainAtlas?.compact?.cheekColour
  if(tint && (info.strainAtlas.turn || strain?.image?.width!==1536 || strain?.image?.height!==4096 ||
    tint.source!=='stretch' || tint.row!==0 || tint.width!==768 || tint.height!==224 ||
    tint.neutral!==128 || tint.scale!==127 || !Array.isArray(tint.rect) ||
    tint.rect.length!==4 || tint.rect.some((x,i)=>x!==[.26,.55,.48,.2375][i])))
    throw new AssetMismatch('Invalid compact cheek colour chart')
  if(info.lipAtlas){
    const {layout,voiceRow}=info.lipAtlas
    const [a,b,study]=lips.map(t=>t.image)
    if(!a||!b||a.width!==b.width||a.height!==b.height)
      throw new AssetMismatch('Lip colour and normal sizes disagree')
    if(study&&(a.width!==study.width||a.height!==study.height))
      throw new AssetMismatch('Different mouth layout in material study')
    if(layout){
      const [cols,rows]=layout
      const tile=a.width/cols
      if(!Number.isInteger(tile)||tile*rows+(voiceRow?.tileSize||0)!==a.height||
        (voiceRow&&(voiceRow.offsetY!==tile*rows||voiceRow.tileSize*voiceRow.states.length!==a.width)))
        throw new AssetMismatch('Lip tiles disagree with the expression layout')
    }
  }
  for(const [meta,map] of [[info.strainAtlas,strain],[info.orbitalAtlas,orbital]]){
    if(!meta||!map)continue
    const {width,height}=map.image
    if((meta.width&&width!==meta.width)||(meta.height&&height!==meta.height)||
       (meta.rows&&height%meta.rows)||(meta.columns&&width%meta.columns))
      throw new AssetMismatch('Wrong tile dimensions in '+meta.file)
  }
}
