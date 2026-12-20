"""Additional live end-to-end latency benchmark, fresh prefill and one response per condition."""
from held42 import *
from models import Local, prompt
from collections import defaultdict
def main():
 lock()
 g=dataset()
 cases=[]
 for group in ['test','replica']:
  by=defaultdict(list)
  for r in g[group]:by[r['subject']].append(r)
  cases.extend(item for batch in by.values() for item in batch[:2])
 random.Random(919).shuffle(cases)
 ops=configurations()['prism'];ops.trace=False
 net=Prism();plain=Local('large')
 assert net.m.ids==plain.ids==[32,33,34,35]
 def control(q,options):
  t0=time.perf_counter_ns()
  tokens=plain.net.tokenize(prompt(q,options).encode(),add_bos=False,special=True)
  plain.net.n_tokens=len(net.prefix)
  plain.net.eval(tokens[len(net.prefix):-1]);plain.net.eval(tokens[-1:])
  z=plain.net._ctx.get_logits()
  logits=np.array([z[i] for i in plain.ids])
  return (time.perf_counter_ns()-t0)/1e6,logits
 def adapted(q,options):
  t0=time.perf_counter_ns()
  net.prepare(q,options)
  z=net.finish(ops)
  return (time.perf_counter_ns()-t0)/1e6,z
 q,opts='Quanto vale tre?',list('1234')
 adapted(q,opts);plain.net.eval(net.prefix)
 for _ in range(2):control(q,opts);adapted(q,opts)
 reference={r['row']:r for r in map(json.loads,(ROOT/'held.jsonl').read_text().splitlines())}
 out=[]
 for i,r in enumerate(cases):
  a=dict(row=r['row'],first='base' if i%2==0 else 'prism')
  for name,fn in ([('base',control),('prism',adapted)][::1 if i%2==0 else -1]):
   dt,z=fn(r['q'],r['opts']);a[name]=dt
   expected=reference[r['row']]['predictions'][name]['z']
   a[name+'_maxerr']=float(np.max(np.abs(z-expected)))
   a[name+'_match']=int(z.argmax()==np.argmax(expected))
  assert a['prism_match'] and a['base_match']
  out.append(a)
  if (i+1)%6==0:print(i+1,flush=True)
 (ROOT/'timings.json').write_text(json.dumps(out,indent=2))
 net.close();plain.close()
if __name__=='__main__':main()

