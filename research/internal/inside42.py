"""Hexaprism 4.2, internal last-token interventions in Qwen on CPU."""
from inside41 import *
STAGES=(1,2,3,4)
class Prism(Inside):
 def _cb(self,p,ask,ignored):
  ok=super()._cb(p,ask,ignored)
  if ask or self.pre or self.failure or not self.active:return ok
  try:
   name=self.g.ggml_get_name(p)
   if name not in TAPS:return ok
   j=TAPS.index(name)
   if j not in STAGES or self.action is None:return ok
   start=time.perf_counter_ns()
   a=self.layers[j].copy()
   z=self.action(j,self.layers[:j+1],self.options[:j+1])
   if z is not None:
    z=np.ascontiguousarray(z,dtype=np.float32)
    assert z.shape==(H,) and np.isfinite(z).all()
    assert self.g.ggml_nrows(p)==1
    self.g.ggml_backend_tensor_set(p,z.ctypes.data,0,H*4)
    check=np.empty_like(z)
    self.g.ggml_backend_tensor_get(p,check.ctypes.data,0,H*4)
    if not np.array_equal(check,z):raise ValueError('Errore di scrittura')
    self.layers[j]=z
    self.rel[j-1]=float(np.linalg.norm(z-a)/np.linalg.norm(a))
   self.hook_us+=(time.perf_counter_ns()-start)/1000.
  except BaseException as e:self.failure=e
  return ok
 def finish(self,action=None):
  self.action=action;self.rel=np.zeros(4);self.hook_us=0
  if action is not None and hasattr(action,'reset'):action.reset()
  return super().finish(None)
 def snapshot(self):
  ctx=self.net._ctx.ctx
  n=ll.llama_state_seq_get_size(ctx,0);buf=(C.c_uint8*n)()
  assert n>0
  got=ll.llama_state_seq_get_data(ctx,buf,n,0)
  if got!=n:raise RuntimeError('Stato del prefisso incompleto')
  return dict(kv=np.ctypeslib.as_array(buf).copy(),stop=self.stop,last=self.last,options=self.options.copy())
 def restore(self,d):
  self.stop=int(d['stop']);self.last=int(d['last']);self.options=d['options']
  self.net._ctx.kv_cache_clear()
  data=np.ascontiguousarray(d['kv'],np.uint8)
  k=ll.llama_state_seq_set_data(self.net._ctx.ctx,data.ctypes.data_as(C.POINTER(C.c_uint8)),len(data),0)
  if k!=len(data):raise RuntimeError('Ripristino del prefisso non riuscito')
  self.net.n_tokens=self.stop
if __name__=='__main__':
 m=Prism()
 m.prepare('Quanto vale due?',list('1234'))
 snap=m.snapshot()
 a=m.finish()
 b=m.finish(lambda j,l,o:l[-1])
 c=m.finish(lambda j,l,o:l[-1][::-1] if j==1 else None)
 m.prepare('Scegli una vocale',list('BTAX'))
 m.restore(snap);d=m.finish()
 print(a,b,c,d,len(snap['kv']))
 assert np.array_equal(a,b) and not np.allclose(a,c) and np.array_equal(a,d)
 m.close()
