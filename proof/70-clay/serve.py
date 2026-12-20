"""Loopback-only viewer for released study artifacts, never the source directories."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
THREE = HERE.parents[1] / 'node_modules/three'
FILES = {'/': HERE/'index.html', '/viewer.js': HERE/'viewer.js'}
for entry in ('guide.png','cameras.json'):
    FILES['/'+entry]=HERE.parent/'71-cameras'/entry
for lib in ['build/three.module.min.js', 'build/three.core.min.js', 'LICENSE',
            'examples/jsm/loaders/GLTFLoader.js', 'examples/jsm/controls/OrbitControls.js',
            'examples/jsm/utils/BufferGeometryUtils.js', 'examples/jsm/utils/SkeletonUtils.js']:
    FILES['/three/'+lib] = THREE/lib
BASE = {'orla': '69-dense', 'arun': '67-direct'}
for name, previous in BASE.items():
    FILES[f'/{name}/previous.glb'] = HERE.parent/previous/name/'head.glb'
    FILES[f'/{name}/clay.glb'] = HERE/name/'clay.glb'
    for version in ('previous','clay'):
        FILES[f'/{name}/{version}.bin']=HERE/name/(version+'.bin')


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        if path == '/state.json':
            current = {}
            for name in BASE:
                receipt = HERE/name/'live.json'
                if receipt.exists():
                    current[name] = json.loads(receipt.read_text())
                    light=receipt.with_name('light.json')
                    if light.exists():
                        data=json.loads(light.read_text())
                        if current[name]['sha']==data['clay']['source']:
                            current[name]['light']=data
                    reference=HERE.parent/'71-cameras'/name/'reference.json'
                    if reference.exists():
                        data=json.loads(reference.read_text())
                        if current[name]['sha']==data['input']:
                            current[name]['pivotMm']=data['origin']
            data = json.dumps(current).encode()
            mime = 'application/json'
        elif path in FILES and FILES[path].is_file():
            data = FILES[path].read_bytes()
            mime = {'.glb':'model/gltf-binary','.js':'text/javascript','.png':'image/png','.json':'application/json',
                    '.html':'text/html'}.get(FILES[path].suffix,'text/plain')
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-type', mime+'; charset=utf-8' if mime.startswith('text/') else mime)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        if self.path != '/state.json':
            super().log_message(fmt, *args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=5199)
    server = ThreadingHTTPServer(('127.0.0.1',parser.parse_args().port), Handler)
    print(f'http://127.0.0.1:{server.server_port}/',flush=True)
    server.serve_forever()
