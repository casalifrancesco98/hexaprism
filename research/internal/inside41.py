"""Hexaprism 4.1. Read 6 intervening residuals and write back at ffn_inp-27, CPU."""
from models import *
import numpy as np
from unittest.mock import patch
import ctypes as C
import llama_cpp as llama
from llama_cpp import llama_cpp as ll
DEPTH=(7,11,15,19,23,26)
TAPS=[('l_out-'+str(k)).encode() for k in DEPTH]
DEST=b'ffn_inp-27'
AFTER=b'l_out-27'
H=1536
def ggml():
 root=Path(llama.__file__).parent/'lib'
 filename=next((x for x in ('libggml-base.so','ggml-base.dll','libggml-base.dll','libggml-base.dylib') if (root/x).exists()),None)
 if not filename:raise RuntimeError('Serve la libreria ggml-base di llama-cpp-python 0.3.38 per CPU')
 dll=C.CDLL(str(root/filename))
 for name,ret in [('ggml_get_name',C.c_char_p),('ggml_nelements',C.c_int64),('ggml_nrows',C.c_int64),('ggml_nbytes',C.c_size_t),('ggml_is_contiguous',C.c_bool),('ggml_backend_tensor_get',None),('ggml_backend_tensor_set',None)]:
  f=getattr(dll,name);f.restype=ret;f.argtypes=[C.c_void_p]+([] if ret else [C.c_void_p,C.c_size_t,C.c_size_t])
 return dll
class Inside:
 def __init__(self,threads=6):
  if llama.__version__!='0.3.38':raise RuntimeError('Richiesto llama-cpp-python==0.3.38')
  self.g=ggml();self.active=False;self.failure=None;self.target=None
  self.tap_names=set(TAPS+[DEST,AFTER])
  self.func=ll.ggml_backend_sched_eval_callback(self._cb)
  old=ll.llama_context_default_params
  def attach():
   params=old();params.cb_eval=self.func;return params
  # Only while creating this private, single-threaded Python object.
  with patch.object(ll,'llama_context_default_params',attach):
   self.m=Local('large',threads=threads)
  self.net=self.m.net
  assert self.net.n_embd()==H and int(self.net.metadata['qwen2.block_count'])==28
  self.prefix=[];self.last=None
 def close(self):self.m.close()
 def _cb(self,p,ask,ignored):
  if not self.active:return False if ask else True
  try:
   name=self.g.ggml_get_name(p)
   if ask:return name in self.tap_names
   if self.failure:return True
   n=self.g.ggml_nrows(p)
   if not (n>0 and self.g.ggml_nelements(p)==n*H and self.g.ggml_nbytes(p)==4*n*H and self.g.ggml_is_contiguous(p) and C.cast(p,C.POINTER(C.c_int))[0]==0):
    raise ValueError(f'Tensore inatteso {name} {n}')
   arr=np.empty(H,dtype=np.float32)
   self.g.ggml_backend_tensor_get(p,arr.ctypes.data,(n-1)*H*4,H*4)
   if name in TAPS:
    j=TAPS.index(name)
    if self.pre:
     if n!=self.npre:raise ValueError((n,self.npre))
     for i,ix in enumerate(self.index):
      if not 0<=ix<n:raise ValueError((ix,n))
      v=self.options[j,i]
      self.g.ggml_backend_tensor_get(p,v.ctypes.data,ix*H*4,H*4)
    else:self.layers[j]=arr
   elif not self.pre and name==DEST:
    if n!=1 or self.seen!=TAPS:raise ValueError(('ordine',self.seen))
    self.before=arr.copy()
    if self.target is not None:
     tic=time.perf_counter_ns()
     z=self.target(self.layers,self.options,arr.copy())
     if z is not None:
      z=np.ascontiguousarray(z,dtype=np.float32)
      if z.shape!=(H,) or not np.isfinite(z).all():raise ValueError('Attivazione non valida')
      self.g.ggml_backend_tensor_set(p,z.ctypes.data,0,H*4)
      check=np.empty_like(z)
      self.g.ggml_backend_tensor_get(p,check.ctypes.data,0,H*4)
      if not np.array_equal(check,z):raise ValueError('Mancata conferma della scrittura')
      self.delta=float(np.linalg.norm(z-arr)/np.linalg.norm(arr))
     self.us=(time.perf_counter_ns()-tic)/1000.
   elif not self.pre and name==AFTER:self.after=arr.copy()
   self.seen.append(name)
  except BaseException as e:self.failure=e
  return True
 def _eval(self,tokens,pre):
  self.pre=pre;self.active=True;self.failure=None;self.seen=[]
  try:self.net.eval(tokens)
  finally:self.active=False
  if self.failure:raise self.failure
  if self.seen!=TAPS+[DEST,AFTER]:raise ValueError(self.seen)
 def tokenize(self,s):return self.net.tokenize(s.encode('utf8'),add_bos=False,special=True)
 def prepare(self,q,choices):
  # All candidates end before the final assistant token.
  promptstr=prompt(q,choices);full=self.tokenize(promptstr)
  pref=promptstr.index('<|im_start|>user\n')+len('<|im_start|>user\n')
  h=self.tokenize(promptstr[:pref])[:-1]
  assert full[:len(h)]==h
  if not self.prefix:
   self.prefix=h
   self.net.eval(h)
  assert self.prefix==h
  self.net.n_tokens=len(h);self.last=full[-1]
  self.npre=len(full)-1-len(h)
  if not 0<self.npre<510:raise ValueError('Domanda troppo lunga per questo esperimento')
  self.index=[];cursor=pref+len(q)
  for opt in choices:
   cursor+=4+len(opt)
   ids=self.tokenize(promptstr[:cursor])
   j=len(ids)-1
   while j>len(h) and ids[j]!=full[j]:j-=1
   self.index.append(j-len(h))
  if len(set(self.index))!=4:raise ValueError('Posizioni delle opzioni non distinte')
  self.options=np.empty((6,4,H),np.float32)
  self._eval(full[len(h):-1],True)
  self.stop=len(full)-1
  assert self.stop==self.net.n_tokens
  return len(full)
 def finish(self,target=None):
  # Each condition recomputes the last input token. The KV prefix is identical.
  if self.last is None:raise RuntimeError('Manca il prefisso')
  self.net.n_tokens=self.stop
  self.target=target;self.delta=0.;self.us=0.;self.layers=np.empty((6,H),np.float32)
  self._eval([self.last],False)
  z=self.net._ctx.get_logits()
  return np.array([z[i] for i in self.m.ids],np.float32)
if __name__=='__main__':
 m=Inside()
 m.prepare('Quanto vale due?',list('1234'))
 a=m.finish();b=m.finish(lambda z,v,u:u)
 c=m.finish(lambda z,v,u:u[::-1]);d=m.finish()
 print(a,b,c,d)
 assert np.array_equal(a,b) and not np.allclose(a,c) and np.array_equal(a,d)
 print([np.linalg.norm(q) for q in m.layers],np.linalg.norm(m.before),np.linalg.norm(m.after))
 m.close()
