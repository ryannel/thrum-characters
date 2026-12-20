"""Read-only, local review of two isolated portraits. No general file server."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PEOPLE = ('orla', 'arun')
FILES = {'/': HERE/'index.html', '/viewer.js': HERE/'viewer.js', '/study.css': HERE/'study.css'}
for lib in ['build/three.module.min.js','build/three.core.min.js','LICENSE',
            'examples/jsm/loaders/GLTFLoader.js', 'examples/jsm/controls/OrbitControls.js',
            'examples/jsm/utils/BufferGeometryUtils.js', 'examples/jsm/utils/SkeletonUtils.js']:
    FILES['/three/'+lib]=ROOT/'node_modules/three'/lib
for module in 'studio materials oral cornea ocular lash beard assets performance poses'.split():
    FILES['/web/'+module+'.js']=ROOT/'web'/(module+'.js')
for name in PEOPLE:
    folder=HERE/name
    FILES[f'/{name}/previous.glb']=HERE.parent/'70-clay'/name/'clay.glb'
    FILES[f'/{name}/clay.glb']=folder/'clay.glb'
    FILES[f'/{name}/preview.jpg']=folder/'preview.jpg'
    for i in range(1,11):
        FILES[f'/{name}/cell-{i:02}.png']=folder/f'cell-{i:02}.png'
    for asset in ('asset.json','lod0.glb','wrinkles.png','blink.png','strain.png'):
        FILES[f'/characters/{name}/{asset}']=folder/'actor'/('face.glb' if asset=='lod0.glb' else asset)
TYPES={'.glb':'model/gltf-binary','.png':'image/png','.jpg':'image/jpeg','.js':'text/javascript',
       '.css':'text/css','.html':'text/html; charset=utf-8','.json':'application/json'}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path=urlsplit(self.path).path
        if path=='/state.json':
            data=json.dumps({n:json.loads((HERE/n/'study.json').read_text()) for n in PEOPLE}).encode()
            mime=TYPES['.json']
        elif path in FILES and FILES[path].is_file():
            file=FILES[path]
            data=file.read_bytes()
            mime=TYPES.get(file.suffix,'text/plain')
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):
            pass

    def log_message(self, fmt, *args):
        if args and str(args[1]) != '200':
            super().log_message(fmt,*args)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',type=int,default=5200)
    port=p.parse_args().port
    with ThreadingHTTPServer(('127.0.0.1',port),Handler) as server:
        print(f'http://127.0.0.1:{port}/',flush=True)
        server.serve_forever()
