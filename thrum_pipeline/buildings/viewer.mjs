// Self-contained local review. No remote fonts, models or viewer dependencies.
import * as T from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'

const el = id => document.getElementById(id)
const { design } = JSON.parse(el('spec').textContent)
const renderer = new T.WebGLRenderer({ antialias: true, canvas: el('canvas') })
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
renderer.shadowMap.enabled = true
renderer.shadowMap.type = T.PCFShadowMap
renderer.toneMapping = T.ACESFilmicToneMapping
const camera = new T.PerspectiveCamera(36, 1, .025, 250)
const controls = new OrbitControls(camera, renderer.domElement)
controls.maxPolarAngle = Math.PI * .51
controls.minDistance = .3
controls.maxDistance = 70
const scene = new T.Scene()
scene.background = new T.Color(0xecebe6)
const env = new T.PMREMGenerator(renderer)
scene.environment = env.fromScene(new RoomEnvironment(), .03).texture
scene.environmentIntensity = .16
env.dispose()
const ground = new T.Mesh(new T.PlaneGeometry(200, 200),
  new T.MeshStandardMaterial({ color: 0xe9e6db, roughness: 1 }))
ground.rotation.x = -Math.PI / 2
ground.position.y = -.005
ground.receiveShadow = true
const sun = new T.DirectionalLight(0xffe6c6, 3.65)
sun.castShadow = true
const d = Math.max(design.width, design.depth, design.eaves + design.rise)
Object.assign(sun.shadow.camera, { left: -d, right: d, top: d, bottom: -d, near: .1, far: d*6 })
sun.shadow.camera.updateProjectionMatrix()
sun.shadow.mapSize.set(2048, 2048)
sun.shadow.normalBias = .009
sun.shadow.bias = -.00012
scene.add(ground, sun, new T.HemisphereLight(0xe8f1ff, 0xf6dec3, .45))

const redraw = () => renderer.render(scene, camera)
function daylight() {
  const theta = Number(el('sun').value) * Math.PI / 180
  sun.position.set(2*d*Math.sin(theta), 1.55*d, 2*d*Math.cos(theta))
  redraw()
}
function resize() {
  const {clientWidth:w,clientHeight:h} = renderer.domElement
  renderer.setSize(w,h,false)
  camera.aspect = w/h
  camera.updateProjectionMatrix()
  redraw()
}
window.addEventListener('resize',resize)
controls.addEventListener('change',redraw)
el('sun').oninput = daylight
const b = design.depth/2
const a = design.width/2
const z = design.eaves*.68
const door = design.walls.front.find(o => o.kind === 'door')
const eyeDistance = Math.max(5,door.width*1.88,door.height*1.8)
const firstPane = design.walls.right.find(o => o.kind === 'window')
const points = {
  Street: [[d*1.12,z+d*.32,d*1.6],[0,z,0],38],
  Rear: [[-d*1.2,z+d*.55,-d*1.55],[0,z,0],38],
  Window: [[a+3.1,2.1,1.8-(firstPane?.center??0)],[a,firstPane ? firstPane.sill+firstPane.height/2 : 2,-(firstPane?.center??0)],49],
  Entry: [[door.center-.91,1.77,b+eyeDistance],[door.center,door.sill+door.height*.52,b],48],
  Inside: [[.1,1.95,b-.59],[0,2.32,0],68],
  Section: [[d*.99,d*1.4,d*1.21],[0,z*.67,0],49],
}
if (!firstPane) delete points.Window
const leaves = [], roof = []
function pose() {
  const view = el('view').value
  const [eye,aim,fov] = points[view]
  camera.position.set(...eye)
  controls.target.set(...aim)
  const outside = ['Street','Rear','Section'].includes(view)
  document.querySelector('header').hidden = !outside
  if (outside && camera.aspect < 1.15) camera.position.sub(controls.target).multiplyScalar(1.15/camera.aspect).add(controls.target)
  camera.fov = fov
  camera.updateProjectionMatrix()
  controls.update()
  roof.forEach(n => { n.visible = view !== 'Section' })
  renderer.toneMappingExposure = view === 'Inside' ? 1.55 : 1
  redraw()
}
function swing() {
  const fraction = Number(el('door').value)/90
  for (const leaf of leaves) leaf.rotation.y = fraction * T.MathUtils.degToRad(leaf.userData.swing_degrees)
  redraw()
}
for (const name of Object.keys(points)) el('view').add(new Option(name,name))
el('view').onchange = pose
el('door').oninput = swing
resize()
daylight()
const bytes = Uint8Array.from(atob(el('asset').textContent), c => c.charCodeAt(0))
new GLTFLoader().parse(bytes.buffer, '', ({scene:model}) => {
  model.traverse(obj => {
    const name = obj.userData.name || obj.name
    if (/^(Roof|Structure[.]?(Rafters|Truss))/.test(name)) roof.push(obj)
    if (obj.userData.swing_degrees) leaves.push(obj)
    if (obj.isMesh) {
      obj.castShadow = obj.material.name !== 'Glazing'
      obj.receiveShadow = true
    }
  })
  if (leaves.length !== 2 || !roof.length) throw Error('Missing door or roof nodes')
  scene.add(model)
  pose()
  el('status').textContent = 'Drag to orbit · Scroll to zoom'
  el('panel').disabled = false
}, error => { el('status').textContent = String(error) })
