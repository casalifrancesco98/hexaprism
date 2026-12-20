"""Hexaprism 4.2 • Endpoint GGUF locale. Classificazione a scelta chiusa."""
import hashlib, os, time, math, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
MODELS={
 'small':('qwen2.5-0.5b-instruct-q4_k_m.gguf','74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db','https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf'),
 'large':('qwen2.5-1.5b-instruct-q4_k_m.gguf','183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4','https://registry.ollama.ai/v2/library/qwen2.5/blobs/sha256:183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4')}
def local_path(k):
 return Path(os.environ.get("HEX_"+k.upper(),str(ROOT/'models'/MODELS[k][0])))
def integrity(p,h):
 with p.open('rb') as f:
  return hashlib.file_digest(f,'sha256').hexdigest()==h
def download(k):
 import urllib.request,shutil
 p=local_path(k);p.parent.mkdir(parents=True,exist_ok=True)
 name,dig,url=MODELS[k]
 if p.exists():
  if integrity(p,dig):return
  raise ValueError(f'File diverso dal modello previsto. Controlla {p}')
 temp=p.with_suffix('.part')
 print('Scaricamento',name,flush=True)
 with urllib.request.urlopen(url,timeout=180) as r,temp.open('wb') as f:shutil.copyfileobj(r,f)
 if not integrity(temp,dig):raise ValueError('File incompleto o diverso, ripetere il download')
 temp.replace(p)
def chat(question,system):
 if any(x in (system+question) for x in ('<|','|>')):raise ValueError('Delimitatore riservato')
 return '<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n'+question+'<|im_end|>\n<|im_start|>assistant\n'
def prompt(q,options):
 if len(options)!=4 or not all(isinstance(s,str) and s.strip() for s in [q,*options]):raise ValueError('Servono una domanda e quattro opzioni')
 return chat(q+'\n'+'\n'.join(l+'. '+s for l,s in zip('ABCD',options)),'Rispondi solo con la lettera della risposta corretta: A, B, C o D.')
def probabilities(logits):
 p=[math.exp(v-max(logits)) for v in logits]
 return [v/sum(p) for v in p]
class Local:
 def __init__(self,k,threads=6,n_ctx=1024,verify=True):
  import llama_cpp
  p=local_path(k)
  if not p.is_file():raise ValueError('Manca il modello. Esegui python models.py install')
  if verify and not integrity(p,MODELS[k][1]):raise ValueError('Pesi diversi da quelli calibrati')
  self.k=k
  self.net=llama_cpp.Llama(model_path=str(p),n_ctx=n_ctx,n_batch=512,n_threads=threads,n_threads_batch=threads,n_gpu_layers=0,verbose=False)
  self.ids=[]
  for c in 'ABCD':
   a=self.net.tokenize(c.encode(),add_bos=False)
   if len(a)!=1:raise ValueError('Lettera con più token')
   self.ids+=a
 def evaluate(self,source,reuse=True):
  net=self.net
  tokens=net.tokenize(source.encode(),add_bos=False,special=True)
  if len(tokens)>=net.n_ctx():raise ValueError('Richiesta troppo lunga per il contesto')
  n=0
  if reuse:
   for old,new in zip(net.input_ids[:net.n_tokens],tokens[:-1]):
    if int(old)!=new:break
    n+=1
  net.n_tokens=n
  net.eval(tokens[n:])
  return len(tokens),n
 def pick(self,q,options,reuse=True):
  start=time.perf_counter()
  tokens,n=self.evaluate(prompt(q,options),reuse)
  logits=self.net._ctx.get_logits()
  z=[float(logits[i]) for i in self.ids]
  p=probabilities(z)
  return dict(answer='ABCD'[p.index(max(p))],p=p,logits=z,tokens=tokens,prefix=n,ms=1000*(time.perf_counter()-start))
 def close(self):self.net.close()
if __name__=='__main__' and sys.argv[1:]==['install']:
 download('large')
 print('Modello verificato')

