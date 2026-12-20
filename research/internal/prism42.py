"""Hexaprism 4.2. No access to final logits during inference."""
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
WEIGHTS=ROOT/'weights'
B=np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]],np.float32)/2
POWERS=np.array([0.,.35,1.,-.5])
def unit(a):
 return a/(np.linalg.norm(a,axis=-1,keepdims=True)+1e-8)
def center(a):
 return a-a.mean(axis=-1,keepdims=True)
def soft(a):
 b=np.exp(a-a.max(axis=-1,keepdims=True))
 return b/b.sum(axis=-1,keepdims=True)
def signals(j,l,o):
 h,g=l[...,j,:],l[...,j-1,:]
 a,b=o[...,j,:,:],o[...,j-1,:,:]
 return [unit(t) for t in (h,g,h-g,a[...,::4],b[...,::4],(a-b)[...,::4])]
def load_weights(name):
 with np.load(WEIGHTS/(name+'.npz'),allow_pickle=False) as d:return dict(d)
class Route:
 def __init__(self,w,gate=None,power=None,visits=4,rotate=True,trace=False):
  self.w,self.gate,self.fixed,self.visits,self.rotate,self.trace=w,gate,power,visits,rotate,trace
  self.reset()
 def reset(self):
  self.history=[];self.last=None;self.alpha=None;self.forecast=None
 def __call__(self,j,l,o):
  if j>self.visits:return
  w=self.w;prefix=str(j)+'_'
  probes=[]
  for k,x in enumerate(signals(j,l,o)):
   key=prefix+str(k)
   probes.append(((x-w[key+'m'])@w[key+'w']).reshape(4))
  raw=center(np.stack(probes))
  emb=raw@B
  if self.rotate:emb=np.einsum('bi,bij->bj',emb,w[prefix+'R'])
  paths=unit(emb)
  seed=unit(paths.mean(0))
  align=paths@seed
  weights=soft(w[prefix+'prior']+align*.85)
  core=weights@paths
  # Return to the centre, with a damped contribution from its previous state.
  if self.last is not None:core=.75*core+.25*self.last
  self.last=core
  votes=core@B.T
  if j==1:
   spread=np.sort(votes)
   self.features=np.r_[votes,spread[-1]-spread[-2],np.linalg.norm(core),
     align,np.linalg.norm(emb,axis=1),np.linalg.norm(l[-1]),np.linalg.norm(l[-1]-l[-2]),
     np.std(np.linalg.norm(o[-1],axis=1)),np.mean(np.argmax(paths@B.T,axis=1)==np.argmax(votes))]
   if self.fixed is None:
    g=self.gate
    v=np.clip((self.features-g['m'])/g['scale'],-3,3)
    self.forecast=(v@g['W']+g['c']).tolist()
    self.alpha=float(POWERS[int(np.argmax(self.forecast))])
   else:self.alpha=float(self.fixed)
  if self.trace:
   self.history.append(dict(depth=(j+2)*4,weights=weights.tolist(),paths=paths.tolist(),core=core.tolist(),votes=votes.tolist()))
  if self.alpha==0:return
  direction=unit(votes@w[prefix+'D'])
  step=min(np.linalg.norm(l[-1])*.028,1.8)*np.minimum(1.,np.linalg.norm(core)*1.6)
  return l[-1]+direction*(self.alpha*step)
def configurations():
 w=load_weights('prism')
 return dict(base=None,prism=Route(w,load_weights('gate'),trace=True),
   full=Route(w,power=1),single=Route(w,power=1,visits=1),fixed=Route(w,power=1,rotate=False))

