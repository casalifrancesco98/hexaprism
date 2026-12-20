from prism42 import *
from protocol42 import dataset,read,ids,save
def fit(x,y):
 m=x.mean(0)
 A=(x-m).astype(float);b=y-y.mean(0)
 reg=.7*(A*A).sum()/min(A.shape)
 if A.shape[0]<=A.shape[1]:W=A.T@np.linalg.solve(A@A.T+reg*np.eye(len(A)),b)
 else:W=np.linalg.solve(A.T@A+reg*np.eye(A.shape[1]),A.T@b)
 return m,W.astype(np.float32)
def solve(x,target):
 if x.ndim==2:return fit(x,target)
 return fit(x.reshape(-1,x.shape[-1]),target.reshape(-1,1))
def train():
 g=dataset();assert ids(g)==read('ids.json')
 l=[];o=[];z=[];labels=[]
 for i,r in enumerate(g['fit']):
  with np.load(ROOT/f'cache/fit/{i:04d}.npz') as d:
   assert int(d['row'])==r['row']
   l.append(d['layers']);o.append(d['options']);z.append(d['base'])
   labels.append('ABCD'.index(r['gold']))
 L,O,Z=np.stack(l),np.stack(o),np.stack(z)
 y=np.eye(4,dtype=np.float32)[labels]
 teacher=soft(Z/2.)
 target=.80*center(y)+.20*center(teacher)
 w={};details={}
 for j in range(1,5):
  prefix=str(j)+'_';rots=[];scores=[];angles=[]
  for k,x in enumerate(signals(j,L,O)):
   key=prefix+str(k)
   m,W=solve(x[:480],target[:480])
   pred=unit(center(((x[480:]-m)@W).reshape(-1,4))@B)
   actual=y[480:]@B
   u,s,v=np.linalg.svd(pred.T@actual+10*np.eye(3))
   u[:,-1]*=np.linalg.det(u@v)
   R=u@v
   assert np.linalg.det(R)>.99999
   rots.append(R)
   scores.append(float(((pred@R)*actual).sum(-1).mean()))
   angles.append(float(np.degrees(np.arccos(np.clip((np.trace(R)-1)*.5,-1,1)))))
   w[key+'m'],w[key+'w']=solve(x,target)
  w[prefix+'R']=np.stack(rots).astype(np.float32)
  w[prefix+'prior']=np.clip(center(np.array(scores))*6,-1.2,1.2).astype(np.float32)
  # Linear directions of the frozen network's relative answer logits.
  _,d=fit(unit(L[:,j]),center(Z))
  w[prefix+'D']=unit(d.T)
  details[str(4*(j+2))]=dict(angles_deg=angles,alignment=scores)
  print(j,angles,scores)
 WEIGHTS.mkdir(exist_ok=True)
 np.savez(WEIGHTS/'prism.npz',**w);save('rotation.json',details)
if __name__=='__main__':train()

