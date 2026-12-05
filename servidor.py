"""Servidor local sin dependencias web. No exponer a Internet."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2'); os.environ.setdefault('OMP_NUM_THREADS','2')
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from tempfile import TemporaryDirectory
import json, shutil, webbrowser, argparse
from src.pipeline import run
ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT/'outputs'
class Handler(BaseHTTPRequestHandler):
    def reply(self,status,body,kind='application/json; charset=utf-8'):
        self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
    def error_json(self,status,e): self.reply(status,json.dumps({'error':str(e)},ensure_ascii=False).encode())
    def allowed(self):
        host=self.headers.get('Host',''); origin=self.headers.get('Origin')
        return host in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}') and (not origin or origin in (f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}'))
    def do_GET(self):
        if not self.allowed(): return self.error_json(403,'Solo acceso local')
        if self.path in ('/','/index.html'): self.reply(200,(ROOT/'mvp/index.html').read_bytes(),'text/html; charset=utf-8')
        elif self.path=='/api/results':
            p=OUTPUT/'mvp_resultados.json'
            if p.exists():self.reply(200,p.read_bytes())
            else:self.error_json(404,'Ejecuta primero el modelo o carga los CSV.')
        else:self.error_json(404,'Ruta no disponible')
    def do_POST(self):
        if not self.allowed() or self.path!='/api/run':return self.error_json(403,'Solo acceso local')
        try:
            sizes=list(map(int,self.headers.get('X-File-Sizes','').split(',')))
            if len(sizes)!=3 or min(sizes)<=0 or sum(sizes)!=int(self.headers['Content-Length']) or sum(sizes)>500_000_000:raise ValueError('Tamaño de archivos incorrecto (máximo total 500 MB)')
            with TemporaryDirectory(prefix='credit_radar_') as tmp:
                paths=[]
                for size,name in zip(sizes,['entrenamiento.csv','prueba.csv','mapa_perfiles_reto2.csv']):
                    p=Path(tmp)/name; paths.append(p)
                    with p.open('wb') as f:
                        while size:
                            chunk=self.rfile.read(min(size,1024*1024))
                            if not chunk:raise ValueError('Carga incompleta')
                            f.write(chunk);size-=len(chunk)
                result=run(*paths,OUTPUT)
            self.reply(200,json.dumps(result,ensure_ascii=False,allow_nan=False).encode())
        except Exception as e:self.error_json(400,e)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8765);p.add_argument('--no-browser',action='store_true');a=p.parse_args()
    server=HTTPServer(('127.0.0.1',a.port),Handler);url=f'http://127.0.0.1:{a.port}/'; print('Credit Radar 360:',url,flush=True)
    if not a.no_browser:webbrowser.open(url)
    server.serve_forever()
