"""Paired, full-coverage evaluation. Confidence intervals are exploratory."""
import json, csv, math, statistics as stats
from pathlib import Path
import numpy as np
from collections import Counter
ROOT=Path(__file__).resolve().parent
MODES=['base','prism','full','single','fixed']
def read(p):return json.loads((ROOT/p).read_text(encoding='utf8'))
def save(p,d):(ROOT/p).write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
def exact(a,b):
 n=a+b
 return min(1.,2.*(sum(math.comb(n,i) for i in range(min(a,b)+1))/(2**n))) if n else 1.
def changes(ok,x,y,corpus,ci=False):
 i=ok[x].astype(int);j=ok[y].astype(int);d=i-j
 gain=int(sum(d==1));loss=int(sum(d==-1))
 pair=dict(mode=x,ref=y,hits=int(i.sum()),ref_hits=int(j.sum()),rate=float(i.mean()),n=len(i),delta_pp=float(100*d.mean()),gain=gain,loss=loss,p=exact(gain,loss),changed=sum(r['predictions'][x]['pick']!=r['predictions'][y]['pick'] for r in corpus))
 pair['different_wrong']=pair['changed']-gain-loss
 if ci:
  # Resampling question pairs within subject preserves the balanced design.
  rng=np.random.default_rng(4114)
  size=20000;v=np.zeros(size)
  for subject in sorted(set((r['group'],r['subject']) for r in corpus)):
   mask=np.array([(r['group'],r['subject'])==subject for r in corpus])
   v+=rng.choice(d[mask],size=(size,int(mask.sum()))).sum(1)
  pair['ci_pp']=np.percentile(100*v/len(i),[2.5,97.5]).tolist()
 return pair
def times(rows):
 a,b=[np.array([r[k] for r in rows]) for k in ('base','prism')]
 t=dict(n=len(a),a=float(a.mean()),b=float(b.mean()),med_a=float(np.median(a)),med_b=float(np.median(b)),ms=float((b-a).mean()),extra=float((b.sum()/a.sum()-1)*100))
 paired=np.random.default_rng(412).integers(0,len(a),size=(20000,len(a)))
 t['ci_ms']=np.percentile((b-a)[paired].mean(1),[2.5,97.5]).tolist()
 for name in ['base','prism']:
  t[name+'_same']=sum(r[name+'_match'] for r in rows)
  t[name+'_maxerr']=max(r[name+'_maxerr'] for r in rows)
 t['ci_extra']=np.percentile(100*(b[paired].sum(1)/a[paired].sum(1)-1),[2.5,97.5]).tolist()
 t['faster']=t['ci_extra'][1]<0
 return t

from prism42 import soft,POWERS
from aux42 import estimate
import policy
def boot(v,rows):
 # Same example in both conditions in every resample.
 rng=np.random.default_rng(42)
 total=np.zeros(20000)
 for key in sorted({(r['group'],r['subject']) for r in rows}):
  mask=[(r['group'],r['subject'])==key for r in rows]
  total+=rng.choice(v[mask],size=(len(total),sum(mask))).sum(1)
 return dict(mean=float(v.mean()),ci=np.percentile(total/len(rows),[2.5,97.5]).tolist())
def reliability(rows):
 cal=read('calibration.json');extra=read('secondary.json')
 out={};pred={}
 for k in ('base','prism'):
  raw=np.array([soft(np.asarray(r['predictions'][k]['z'])).max() for r in rows])
  y=np.array([r['predictions'][k]['pick']==r['gold'] for r in rows],int)
  stat=policy.evaluate(list(zip(raw.tolist(),y.tolist())),cal[k])
  p=pred[k]=np.array([policy.score(float(x),cal[k]) for x in raw])
  stat['vs_raw']=boot((p-y)**2-(raw-y)**2,rows)
  stat['vs_constant']=boot((p-y)**2-(cal[k]['rate']-y)**2,rows)
  stat['at70']=next(g for g in stat['selective'] if g['cut']==.7)
  if k=='base':
   plus=pred['aug']=np.array([estimate(r['predictions'][k]['z'],r['trace'][0]['votes'],extra) for r in rows])
   stat['augmented_brier']=float(((plus-y)**2).mean())
   stat['augmented_vs_cal']=boot((plus-y)**2-(p-y)**2,rows)
  out[k]=stat
 return out,pred
def calc(rows):
 def scores(v):
  return {m:np.array([r['predictions'][m]['pick']==r['gold'] for r in v]) for m in MODES}
 ok=scores(rows)
 main={m:changes(ok,m,'base',rows,True) for m in MODES}
 vs={m:changes(ok,'prism',m,rows,True) for m in MODES[2:]}
 for m in MODES:
  values=[r['predictions'][m] for r in rows]
  z=np.array([v['z'] for v in values],float);p=soft(z)
  expected=np.asarray(['ABCD'.index(r['gold']) for r in rows]);one=np.eye(4)[expected]
  main[m].update(nll=float(-np.log(p[np.arange(len(rows)),expected]).mean()),brier4=float(((p-one)**2).sum(1).mean()),top_conf=float(p.max(1).mean()),median_ms=float(np.median([v['ms'] for v in values])),median_us=float(np.median([v['us'] for v in values])),median_rel=np.median([v['relative'] for v in values],axis=0).tolist())
 def subset(v,ci=False):return changes(scores(v),'prism','base',v,ci)
 subjects={s:subset([r for r in rows if r['subject']==s]) for s in sorted({r['subject'] for r in rows})}
 groups={s:subset([r for r in rows if r['group']==s],True) for s in ['test','replica']}
 new={'sociology','college_mathematics','public_relations','high_school_physics'}
 transfer={k:subset([r for r in rows if (r['subject'] in new)==(k=='new')],True) for k in ['new','known']}
 strength={str(a):subset([r for r in rows if r['alpha']==a]) for a in POWERS if any(r['alpha']==a for r in rows)}
 passed=main['prism']['p']<.05 and all(q['delta_pp']>0 for q in groups.values())
 return dict(main=main,versus=vs,subjects=subjects,groups=groups,transfer=transfer,strength=strength,passed=passed,active=sum(r['alpha']!=0 for r in rows),identity_cases=sum(r['identity_error'] is not None for r in rows),
   median_change=float(np.median([r['downstream_norm'] for r in rows])),rotation=changes(ok,'full','fixed',rows,True),depth=changes(ok,'full','single',rows,True))
def main():
 rows=list(map(json.loads,(ROOT/'held.jsonl').read_text().splitlines()))
 assert len(rows)==len(set(r['row'] for r in rows))==720
 assert [r['row'] for r in rows]==read('ids.json')['test']+read('ids.json')['replica']
 result=calc(rows)
 result['reliability'],pred=reliability(rows)
 result['time']=times(read('timings.json'))
 save('results.json',result)
 with (ROOT/'comparisons.csv').open('w',encoding='utf-8-sig',newline='') as f:
  cols=['case','csv_index','cohort','subject','gold',*MODES,'outcome','strength','p_cal_base','p_cal_prism','p_cal_base_center','prefill_ms','prism_last_token_ms',*['change_'+str(j) for j in [12,16,20,24]]]
  writer=csv.writer(f);writer.writerow(cols)
  for i,r in enumerate(rows):
   q=r['predictions'];u,v=q['base']['pick'],q['prism']['pick']
   outcome='same' if u==v else 'gain' if v==r['gold'] else 'loss' if u==r['gold'] else 'different_wrong'
   writer.writerow([i+1,r['row'],r['group'],r['subject'],r['gold'],*[q[k]['pick'] for k in MODES],outcome,r['alpha'],*[pred[k][i] for k in ('base','prism','aug')],r['prefix_ms'],q['prism']['ms'],*q['prism']['relative']])
 print({k:(r['hits'],r['gain'],r['loss'],r['p']) for k,r in result['main'].items()})
 print(result.get('time'))
if __name__=='__main__':main()
