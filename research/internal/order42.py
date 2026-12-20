"""Additional descriptive stress test on positions. Rotate options by one without changing the content."""
from protocol42 import *
from prism42 import configurations
from inside42 import Prism
from collections import defaultdict
def subset():
 g=dataset();assert ids(g)==read('ids.json')
 picked=[]
 for key in ['test','replica']:
  by=defaultdict(list)
  for r in g[key]:by[r['subject']].append(r)
  for subject in sorted(by):picked+=by[subject][2:4]
 assert len(picked)==48
 return picked
def plan():
 return dict(rows=[r['row'] for r in subset()],rotation='BCDA',metric='Compare selected contents and number correct on a fixed cyclic left shift. Exploratory subset of the 720, not an independent test.',script=digest('order42.py'),primary=digest('freeze.json'))
def summarize(out):
 stats={}
 for key in ['base','prism']:
  old=[r[key]['before']==r['gold'] for r in out]
  new=[r[key]['content']==r['gold'] for r in out]
  stats[key]=dict(n=len(out),consistent=sum(r[key]['before']==r[key]['content'] for r in out),old=sum(old),new=sum(new),lost=sum(x and not y for x,y in zip(old,new)),won=sum(y and not x for x,y in zip(old,new)),both=sum(x and y for x,y in zip(old,new)))
 return stats
def run():
 p=plan()
 if '--plan' in sys.argv:
  save('order_plan.json',p);print(digest('order_plan.json'));return
 assert p==read('order_plan.json')
 for file,expected in read('freeze.json').items():assert digest(file)==expected
 ref={r['row']:r for r in map(json.loads,(ROOT/'held.jsonl').read_text().splitlines())}
 assert len(ref)==720
 m=Prism();routes=configurations();out=[]
 for i,r in enumerate(subset()):
  a=r['opts'];m.prepare(r['q'],a[1:]+a[:1])
  record=dict(row=r['row'],gold=r['gold'],subject=r['subject'])
  for key in ['base','prism'][::1 if i%2==0 else -1]:
   z=m.finish(routes[key])
   record[key]=dict(z=z.tolist(),before=ref[r['row']]['predictions'][key]['pick'],letter='ABCD'[int(z.argmax())],content='BCDA'[int(z.argmax())])
  out.append(record)
  if (i+1)%12==0:print(i+1,flush=True)
 m.close();save('order_check.json',dict(records=out,stats=summarize(out)));print(summarize(out))
if __name__=='__main__':run()
