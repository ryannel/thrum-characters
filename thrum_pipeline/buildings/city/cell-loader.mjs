// Both the straight street and block viewers use the same verified glTF resources.
import * as T from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'

export function createLibrary(world, el){
  for(const info of world.credits||[]){
    el('credits').hidden=false
    const p=document.createElement('p')
    p.textContent=info.credit
    for(const [text,href] of [['Source',info.link],['Licence',info.license_url]]){
      if(typeof href!=='string'||!href.startsWith('https://'))continue
      const a=Object.assign(document.createElement('a'),{href,textContent:text,rel:'noopener noreferrer',target:'_blank'})
      p.append('  ',a)
    }
    el('credits').append(p)
  }
  const {files}=world
  const offline=!!el(Object.keys(files)[0])
  // Keep a small pool of requests. A skyline can reference dozens of files.
  const waiting=[]
  let inflight=0
  async function download(file){
    if(inflight>=4)await new Promise(resolve=>waiting.push(resolve))
    else inflight++
    try{
      const response=await fetch(file)
      if(!response.ok)throw Error('Unable to fetch '+file)
      return new Uint8Array(await response.arrayBuffer())
    }finally{
      if(waiting.length)waiting.shift()()
      else inflight--
    }
  }
  const read=async file=>{
    if(!Object.hasOwn(files,file))throw Error('Missing asset in build manifest')
    let data
    if(offline){
      const encoded=atob(el(file).textContent)
      data=new Uint8Array(encoded.length)
      for(let i=0;i<encoded.length;i++) data[i]=encoded.charCodeAt(i)
      if(!/\.(?:png|jpg)$/.test(file)){
        const stream=new Blob([data]).stream().pipeThrough(new DecompressionStream('gzip'))
        data=new Uint8Array(await new Response(stream).arrayBuffer())
      }
    }else{
      data=await download(file)
    }
    if(data.length!==files[file].bytes)throw Error('Truncated cell file')
    const digest=new Uint8Array(await crypto.subtle.digest('SHA-256',data))
    if(Array.from(digest,b=>b.toString(16).padStart(2,'0')).join('')!==file.split('.')[0])
      throw Error('Stale cell dependency')
    return data
  }
  const textures=new Map()
  const texture=file=>{
    if(!textures.has(file))textures.set(file,read(file).then(data=>
      URL.createObjectURL(new Blob([data],{type:file.endsWith('png')?'image/png':'image/jpeg'}))))
    return textures.get(file)
  }
  const palette=new Map()
  const mime='application/octet-stream'
  const open=async (asset,cell)=>{
    const urls={}
    let buffer
    try{
      await Promise.all(asset.files.map(async file=>{
        if(file===asset.uri)return
        if(file.endsWith('bin')){
          buffer=URL.createObjectURL(new Blob([await read(file)],{type:mime}))
          urls[file]=buffer
        }else urls[file]=await texture(file)
      }))
      const manager=new T.LoadingManager()
      manager.setURLModifier(file=>{
        if(!Object.hasOwn(urls,file))throw Error('Undeclared URL')
        return urls[file]
      })
      const json=new TextDecoder().decode(await read(asset.uri))
      const {scene:group,parser}=await new GLTFLoader(manager).parseAsync(json,'')
      let tris=0
      group.traverse(mesh=>{
        if(!mesh.isMesh)return
        const mat=mesh.material
        for(const field of ['map','normalMap']){
          const tex=mat[field]
          if(!tex)continue
          const index=parser.associations.get(tex)?.textures
          if(index==null||asset===cell?.far)continue
          const info=parser.json.textures[index]
          const key=field+'-'+parser.json.images[info.source].uri+'-'+JSON.stringify(parser.json.samplers[info.sampler])
          if(palette.has(key))mat[field]=palette.get(key)
          else palette.set(key,tex)
        }
        tris+=mesh.geometry.index.count/3
        mesh.receiveShadow=true
        mesh.castShadow=!mat.transparent
      })
      if(tris!==asset.triangles)throw Error('Triangle count changed on import')
      if(cell){
        group.position.set(cell.x,0,-cell.y)
        group.rotation.y=cell.opposite?Math.PI:0
      }
      return group
    }finally{if(buffer)URL.revokeObjectURL(buffer)}
  }
  const remove=group=>{
    group.removeFromParent()
    group.traverse(o=>{
      if(o.isMesh){o.geometry.dispose();o.material.dispose()}
    })
  }

  return {open,remove,palette,offline}
}
