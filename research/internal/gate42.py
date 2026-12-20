"""Learn the protective controller from measured actions on old development questions."""
from prism42 import *
from inside42 import Prism
from protocol42 import dataset,read,ids,save
import time,sys
def collect():
 g=dataset();assert ids(g)==read('ids.json')
 w=load_weights('prism');m=Prism()
 routes=[Route(w,power=a) for a in POWERS[1:]]
 start=time.monotonic();records=[]
 for group in ['protect','validate']:
  for i,r in enumerate(g[group]):
   p=ROOT/f'cache/{group}/{i:04d}.npz'
   for _ in range(100):
    if p.exists():break
    time.sleep(2)
   with np.load(p) as d:
    assert d['row']==r['row']
    m.restore(d)
    z=[d['base']]
    if i%20==0:assert np.array_equal(m.finish(),z[0])
    for route in routes:z.append(m.finish(route))
    assert all(np.array_equal(a.features,routes[0].features) for a in routes)
   records.append(dict(row=r['row'],gold='ABCD'.index(r['gold']),features=routes[0].features.tolist(),logits=np.stack(z).tolist()))
   if i%30==0:
    t=np.array([v['logits'] for v in records]).argmax(-1)==np.array([v['gold'] for v in records])[:,None]
    print(group,i+1,round(time.monotonic()-start,2),t.sum(0),((~t[:,0:1])&t).sum(0),(t[:,0:1]&~t).sum(0),flush=True)
 m.close();save('controller_dev.json',records)
def train_gate():
 data=read('controller_dev.json')
 assert [a['row'] for a in data]==read('ids.json')['protect']+read('ids.json')['validate']
 x=np.array([v['features'] for v in data])
 z=np.array([v['logits'] for v in data])
 y=np.array([v['gold'] for v in data])
 ok=z.argmax(2)==y[:,None]
 idx=np.arange(len(y))
 prob=soft(z/2)[idx,:,y]
 quality=prob-prob[:,:1]
 n=360;m=x[:n].mean(0);scale=np.maximum(x[:n].std(0),1e-5)
 f=np.clip((x-m)/scale,-3,3)
 best=None;dev=[]
 for loss in [1.5,2.,1.]:
  reward=(~ok[:,:1]&ok)*1.-(ok[:,:1]&~ok)*loss+.4*quality
  a=reward[:n].mean(0)
  for reg in [720,180,1800]:
   W=np.linalg.solve(f[:n].T@f[:n]+reg*np.eye(f.shape[1]),f[:n].T@(reward[:n]-a))
   for tax in [.008,0.,.025]:
    c=a-np.array([0,tax,tax,tax])
    choice=(f@W+c).argmax(1)
    verdict=ok[idx,choice]
    gain=int((verdict&~ok[:,0])[n:].sum());harm=int((~verdict&ok[:,0])[n:].sum())
    score=gain-1.5*harm+float(.4*quality[idx,choice][n:].sum())
    dev.append(dict(loss=loss,reg=reg,tax=tax,gain=gain,harm=harm,score=score,usage=np.bincount(choice[n:],minlength=4).tolist()))
    if best is None or score>best[0]:best=score,len(dev)-1,dict(m=m,scale=scale,c=c,W=W)
 print(dev[best[1]])
 np.savez(WEIGHTS/'gate.npz',**best[2])
 save('gate_fit.json',dict(selected=best[1],all=dev))
if __name__=='__main__':
 if '--fit-only' not in sys.argv:collect()
 train_gate()

