"""Loopback-only inspection of approved preview routes. No directory service."""
import argparse
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from urllib.parse import urlsplit
from common import HERE,CACHE,BASE,ROOT,read,sha
from display import WEB,INDEX
from compare import check_export

THREE = ('build/three.module.min.js','build/three.core.min.js','LICENSE',
         'examples/jsm/loaders/GLTFLoader.js','examples/jsm/controls/OrbitControls.js',
         'examples/jsm/utils/BufferGeometryUtils.js','examples/jsm/utils/SkeletonUtils.js')
MIME = {'.glb':'model/gltf-binary','.bin':'application/octet-stream','.png':'image/png',
        '.html':'text/html; charset=utf-8','.jpg':'image/jpeg','.js':'text/javascript',
        '.json':'application/json','.css':'text/css'}


def catalogue():
    from band_views import include
    data = read(INDEX)
    supplemental = include(data)
    from review_state import setup
    routes = {'/':HERE/'review.html','/review.js':HERE/'review.js','/study.css':HERE/'study.css',
              '/review.css':HERE/'review.css'}
    routes.update(setup(data))
    for lib in THREE:
        routes['/three/'+lib] = ROOT/'node_modules/three'/lib
    def allowed(url):
        path = (WEB/url.removeprefix('/view/')).resolve()
        if (not url.startswith('/view/') or not path.is_relative_to(WEB.resolve())
                or path.suffix not in ('.jpg','.bin')):
            raise ValueError('Unlisted asset')
        routes[url] = path
    for name,item in data.items():
        if name not in read(HERE/'cases.json'):
            raise ValueError('Unknown study participant')
        for label,info in item['builds'].items():
            file = supplemental.get((name,label))
            if file is None:
                file = BASE/name/'clay.glb' if label=='legacy' else check_export(name,label)
            if info['url']!='/clay/'+name+'/'+label+'.glb' or sha(file)!=info['sha256']:
                raise ValueError('Unverified GLB for '+label)
            routes[info['url']] = file
        for key,target in item['targets'].items():
            allowed(target['cut'])
            for cell in target['views']:
                allowed(cell['reference'])
                allowed(cell['measured'])
                if cell['restricted'] and sha(routes[cell['reference']])!=sha(routes[cell['measured']]):
                    raise ValueError('Geometry-only preview must equal measured depth')
                for fields in cell['methods'].values():
                    for layer in ('rendered','depth','local','fine'):
                        allowed(fields['base']+layer+'.jpg')
    for url,file in routes.items():
        if not file.is_file():
            raise ValueError('Missing review asset '+url)
    return json.dumps(data,separators=(',',':'),allow_nan=False).encode(),routes


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        if path=='/state.json':
            data,mime = self.server.index,'application/json'
        elif path in self.server.routes:
            file = self.server.routes[path]
            data,mime = file.read_bytes(),MIME.get(file.suffix,'text/plain')
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cache-Control','private, no-store')
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' data:; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        if self.command!='HEAD':
            try:
                self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError):
                pass

    do_HEAD = do_GET

    def log_message(self,*args):
        return


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=5202)
    args = parser.parse_args()
    state,files = catalogue()
    with ThreadingHTTPServer(('127.0.0.1',args.port),Handler) as server:
        server.index,server.routes = state,files
        print(len(files),'private routes',f'http://127.0.0.1:{args.port}/',flush=True)
        server.serve_forever()
