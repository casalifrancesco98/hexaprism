"""Paired internal interventions. freeze.json created before the first held-out prompt."""
from inside42 import Prism
from protocol42 import *
from prism42 import configurations,POWERS
import numpy as np
LOCKED=('protocol42.py','split.json','extra_plan.json','ids.json','benchmark_it.py','plan.json','models.py','inside41.py','inside42.py','train42.py','gate42.py','prism42.py','policy.py','forecast42.py','calibration.json','weights/prism.npz','weights/gate.npz','held42.py','time42.py','gate_fit.json','rotation.json')
def lock():
 assert read('plan.json')['ids_sha256']==digest('ids.json')
 check={s:digest(s) for s in LOCKED}
 if (ROOT/'freeze.json').exists():assert check==read('freeze.json')
 else:save('freeze.json',check)
 return digest('freeze.json')
def run():
 print('Freeze',lock(),flush=True)
 g=dataset();assert ids(g)==read('ids.json')
 rows=g['test']+g['replica']
 out=ROOT/'held.jsonl'
 if out.exists() and '--resume' not in sys.argv:raise FileExistsError('Usare --resume o una cartella separata')
 done=[json.loads(a)['row'] for a in out.read_text().splitlines()] if out.exists() else []
 assert done==[r['row'] for r in rows[:len(done)]]
 operations=configurations()
 net=Prism()
 net.prepare('Quanto fa due più uno?',list('2314'))
 for a in operations.values():net.finish(a)
 t0=time.monotonic()
 with out.open('a',encoding='utf8') as f:
  for i,r in enumerate(rows):
   if i<len(done):continue
   order=list(operations)
   random.Random(420019+i).shuffle(order)
   t1=time.perf_counter_ns()
   tokens=net.prepare(r['q'],r['opts'])
   pre_ms=(time.perf_counter_ns()-t1)*1e-6
   predictions={};h0=None;states={}
   for run in order:
    op=operations[run]
    t1=time.perf_counter_ns()
    z=net.finish(op)
    elapsed_ms=(time.perf_counter_ns()-t1)*1e-6
    if h0 is None:h0=net.layers[0].copy()
    assert np.array_equal(h0,net.layers[0]) and np.isfinite(z).all()
    predictions[run]=dict(z=z.tolist(),pick='ABCD'[int(z.argmax())],ms=elapsed_ms,us=net.hook_us,relative=net.rel.tolist())
    states[run]=net.after.copy()
    if run=='prism':
     alpha=op.alpha
     assert len(op.history)==4 and alpha in POWERS
     trace=op.history;forecast=op.forecast
   assert np.array_equal(states['base'],states['prism'])==(alpha==0)
   assert all(not np.array_equal(states['base'],states[mode]) for mode in ['full','single','fixed'])
   if alpha==0:assert predictions['base']['z']==predictions['prism']['z']
   if alpha==1:assert predictions['full']['z']==predictions['prism']['z']
   check=None
   if i%10==0:
    neutral=net.finish(lambda j,l,o:l[-1])
    check=float(np.max(np.abs(neutral-predictions['base']['z'])))
    assert check==0 and np.array_equal(net.after,states['base'])
   record=dict(i=i,group='test' if i<360 else 'replica',row=r['row'],subject=r['subject'],gold=r['gold'],
    tokens=tokens,prefix_ms=pre_ms,order=order,predictions=predictions,alpha=alpha,forecast=forecast,trace=trace,
    downstream_norm=float(np.linalg.norm(states['prism']-states['base'])),identity_error=check)
   print(json.dumps(record,allow_nan=False),file=f,flush=True)
   if i<3 or (i+1)%10==0:print(i+1,round(time.monotonic()-t0,1),round(pre_ms,2),round(predictions['prism']['ms'],2),flush=True)
 net.close()
if __name__=='__main__':run()
