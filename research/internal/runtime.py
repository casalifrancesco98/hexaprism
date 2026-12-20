"""Hexaprism 1.0. Compare a single question inside Qwen with and without the adapter."""
import json,threading,webbrowser,secrets
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from models import *
from inside42 import Prism
from prism42 import configurations
from policy import score
from protocol42 import digest,read
from aux42 import estimate
def public_cases():
 from benchmark_it import csv,DIGEST
 path=ROOT/'it.csv'
 if not path.exists() or digest(path)!=DIGEST:return {}
 wanted=set(read('ids.json')['test']+read('ids.json')['replica'])
 with path.open(encoding='utf-8-sig',newline='') as f:
  return {i:[r[k].strip() for k in ('Question',*'ABCD')] for i,r in enumerate(csv.DictReader(f)) if i in wanted}
class Experiment:
 def __init__(self):
  self.engine=None
 def close(self):
  if self.engine:self.engine.close();self.engine=None
 def load(self):
  if not self.engine:
   for name,h in read('freeze.json').items():
    if digest(name)!=h:raise ValueError('File differs from the archived study. Check '+name)
   self.engine=Prism()
   try:
    if self.engine.m.ids!=[32,33,34,35]:raise ValueError('Unexpected tokens')
    self.op=configurations()
    self.cal=read('calibration.json')
    self.sec=read('secondary.json')
   except Exception:self.close();raise
 def answer(self,question,options,mode='prism'):
  if mode not in ('prism','single','full','fixed'):raise ValueError('Unknown method')
  if not isinstance(question,str) or not isinstance(options,list) or len(options)!=4 or not all(isinstance(s,str) and s.strip() for s in [question,*options]):raise ValueError('Enter a question and four options')
  options=[s.strip() for s in options]
  if len({s.casefold() for s in options})!=4:raise ValueError('Options must be distinct')
  self.load()
  op=self.op[mode]
  net=self.engine
  start=time.perf_counter_ns()
  try:
   n=net.prepare(question.strip(),options)
   pre=time.perf_counter_ns()
   baseline=net.finish().tolist()
   mid=time.perf_counter_ns()
   adapted=net.finish(op).tolist()
   end=time.perf_counter_ns()
   a,b=probabilities(baseline),probabilities(adapted)
   return dict(base=a,altered=b,mode=mode,token_count=n,prefill=(pre-start)/1e6,base_ms=(mid-pre)/1e6,adapted_ms=(end-mid)/1e6,
              relative=net.rel.tolist(),trace=op.history,alpha=op.alpha,confidence=score(max(a),self.cal['base']),
              prism_confidence=score(max(b),self.cal['prism']) if mode=='prism' else None,
              plus=estimate(baseline,op.history[0]['votes'],self.sec) if mode=='prism' else None)
  except Exception:
   self.close();raise
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*a):pass
 def valid(self):return self.headers.get('Host')==self.server.hostport
 def emit(self,status,body,mime='application/json'):
  self.send_response(status);self.send_header('Content-Type',mime+'; charset=utf-8')
  self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store')
  self.send_header('X-Content-Type-Options','nosniff')
  self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
  self.end_headers()
  try:self.wfile.write(body)
  except (BrokenPipeError,ConnectionResetError):pass
 def do_GET(self):
  if self.valid() and self.path=='/cases' and self.headers.get('X-Hexaprism')==self.server.token:
   return self.emit(200,json.dumps(public_cases()).encode())
  if not self.valid() or self.path!='/':return self.emit(404,b'{}')
  raw=(ROOT/'Internal_Study.html').read_text(encoding='utf8')
  self.emit(200,raw.replace('const bridge=""','const bridge='+json.dumps(self.server.token)).encode(),'text/html')
 def do_POST(self):
  if not self.valid() or self.path!='/infer' or self.headers.get('Origin')!='http://'+self.server.hostport or self.headers.get('X-Hexaprism')!=self.server.token:
   return self.emit(403,b'{}')
  try:
   n=int(self.headers.get('Content-Length','0'))
   if not 0<n<=16000:raise ValueError('Empty or oversized request')
   data=json.loads(self.rfile.read(n))
   with self.server.lock:result=self.server.engine.answer(data.get('q'),data.get('choices'),data.get('mode'))
   status=200
  except Exception as e:
   result=dict(error=str(e) or 'Runtime error');status=400
  self.emit(status,json.dumps(result).encode())
def create_server():
 server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
 server.hostport='127.0.0.1:'+str(server.server_port)
 server.lock=threading.Lock()
 server.token=secrets.token_urlsafe(24);server.engine=Experiment()
 return server
if __name__=='__main__':
 server=create_server();url='http://'+server.hostport+'/'
 print('Hexaprism 1.0 • '+url+' • Press Ctrl+C to stop',flush=True)
 if '--no-browser' not in sys.argv:threading.Timer(.6,webbrowser.open,args=[url]).start()
 try:server.serve_forever()
 except KeyboardInterrupt:pass
 finally:
  server.server_close()
  with server.lock:server.engine.close()

