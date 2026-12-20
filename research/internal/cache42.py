"""Local KV snapshots for development only. Never load external snapshots."""
from inside42 import *
from protocol42 import dataset,ids,read
def collect():
 data=dataset();assert ids(data)==read('ids.json')
 which=['fit'] if '--fit' in sys.argv else ['protect','validate']
 m=Prism();start=time.monotonic();i=0
 for group in which:
  path=ROOT/'cache'/group;path.mkdir(parents=True,exist_ok=True)
  for ix,r in enumerate(data[group]):
   fn=path/f'{ix:04d}.npz'
   if '--resume' in sys.argv and fn.exists():continue
   n=m.prepare(r['q'],r['opts'])
   snap=m.snapshot() if group!='fit' else {}
   base=m.finish()
   tmp=fn.with_suffix('.tmp.npz')
   if group=='fit':snap['options']=m.options
   np.savez(tmp,row=r['row'],layers=m.layers,base=base,tokens=n,**snap)
   tmp.replace(fn);i+=1
   if i<=3 or i%20==0:print(group,i,round(time.monotonic()-start,1),n,flush=True)
 m.close()
if __name__=='__main__':collect()
