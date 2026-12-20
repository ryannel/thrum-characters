"""Loopback-only preview. Expose only the viewer, three.js and named study models."""
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
import argparse

BASE=Path(__file__).resolve().parent
THREE=BASE.parents[1]/'node_modules/three'
FILES={'/':BASE/'index.html','/index.html':BASE/'index.html'}
for lib in ['build/three.module.min.js','build/three.core.min.js','LICENSE',
            'examples/jsm/loaders/GLTFLoader.js','examples/jsm/controls/OrbitControls.js',
            'examples/jsm/utils/BufferGeometryUtils.js','examples/jsm/utils/SkeletonUtils.js']:
    FILES['/three/'+lib]=THREE/lib
FILES['/orla/head.glb']=BASE/'orla/head.glb'
FILES['/previous/head.glb']=BASE.parent/'67-direct/orla/head.glb'

class Handler(SimpleHTTPRequestHandler):
    def translate_path(self,path):
        return str(FILES.get(urlsplit(path).path,BASE/'404.missing'))
    def end_headers(self):
        self.send_header('Cache-Control','no-store')
        super().end_headers()

if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--port',type=int,default=5198)
    server=ThreadingHTTPServer(('127.0.0.1',args.parse_args().port),Handler)
    print(f'http://127.0.0.1:{server.server_port}/',flush=True)
    server.serve_forever()
