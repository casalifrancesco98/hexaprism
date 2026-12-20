from predict42 import Predictor
from protocol42 import *
import numpy as np
from aux42 import estimate
from policy import score
from prism42 import soft
def check():
 g=dataset();data=g['test']+g['replica']
 rows=list(map(json.loads,(ROOT/'held.jsonl').read_text().splitlines()))
 cases=[0,359,360,719]
 cases+= [next(i for i,v in enumerate(rows) if v['alpha']==a) for a in sorted(set(r['alpha'] for r in rows))]
 for mode in ('base','prism','observe'):
  m=Predictor(mode)
  try:
   for i in cases:
    r=rows[i];d=data[i]
    got=m.predict(d['q'],d['opts'])
    k='prism' if mode=='prism' else 'base'
    z=r['predictions'][k]['z']
    expected=soft(np.array(z))
    assert np.allclose(got['probabilities'],expected,atol=1.e-7)
    assert got['answer']==r['predictions'][k]['pick']
    assert got['alpha']==(r['alpha'] if k=='prism' else 0.)
    prob=estimate(z,r['trace'][0]['votes'],read('secondary.json')) if mode=='observe' else score(float(max(expected)),read('calibration.json')[k])
    assert abs(got['confidence']-prob)<1.e-8 and got['review']==(prob<.7)
   print(mode,len(cases),'OK',flush=True)
  finally:m.close()
if __name__=='__main__':check()
