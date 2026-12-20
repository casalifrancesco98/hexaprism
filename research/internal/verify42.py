"""Audit without model or network. With --source, rebuild identifiers and check references against official CSV."""
import sys
import hashlib,random,json,math,csv
from collections import Counter
import numpy as np
from protocol42 import ROOT,read,save,digest,ids,dataset
from prism42 import POWERS,load_weights,B,soft
from policy import score
def main():
 lock=read('freeze.json')
 for file,expected in lock.items():assert digest(file)==expected,file
 plan=read('plan.json')
 assert digest('ids.json')==plan['ids_sha256']
 assert read('secondary.json')['primary']==digest('freeze.json')
 assert read('secondary.json')['script']==digest('aux42.py')
 groups=read('ids.json')
 assert [len(groups[k]) for k in ('fit','protect','validate','unused','test','replica')]==[600,360,120,240,360,360]
 assert len(set(sum(groups.values(),[])))==2040
 if '--source' in sys.argv:
  g=dataset();assert ids(g)==groups
  src=g['test']+g['replica']
 w=load_weights('prism');gate=load_weights('gate')
 assert np.allclose(B.T@B,np.eye(3)) and np.allclose(B.sum(0),0)
 assert all(np.isfinite(v).all() for pack in (gate,w) for v in pack.values())
 for j in range(1,5):
  U=w[str(j)+'_R']
  assert U.shape==(6,3,3) and np.allclose(U.transpose(0,2,1)@U,np.eye(3),atol=2e-6)
  assert np.allclose(np.linalg.det(U),1)
  degrees=np.degrees(np.arccos(np.clip((np.trace(U,axis1=1,axis2=2)-1)/2,-1,1)))
  assert np.allclose(degrees,read('rotation.json')[str(4*(2+j))]['angles_deg'],atol=1e-3)
 dev=read('controller_dev.json');assert [r['row'] for r in dev]==groups['protect']+groups['validate']
 info=read('gate_fit.json')
 assert len(info['all'])==27 and np.argmax([r['score'] for r in info['all']])==info['selected']
 f=np.array([v['features'] for v in dev])
 assert np.allclose(f[:360].mean(0),gate['m'])
 assert np.allclose(f[:360].std(0).clip(min=1e-5),gate['scale'])
 a=(np.clip((f-gate['m'])/gate['scale'],-3,3)@gate['W']+gate['c']).argmax(1)
 assert np.bincount(a[360:],minlength=4).tolist()==info['all'][info['selected']]['usage']
 rows=list(map(json.loads,(ROOT/'held.jsonl').read_text(encoding='utf8').splitlines()))
 assert len(rows)==720
 assert [r['row'] for r in rows]==groups['test']+groups['replica']
 methods=['base','prism','full','single','fixed']
 for data in [rows[:360],rows[360:]]:
  assert sorted(Counter(v['subject'] for v in data).values())==[30]*12
 with (ROOT/'comparisons.csv').open(encoding='utf-8-sig',newline='') as f:tab=list(csv.DictReader(f))
 assert len(tab)==len(rows)
 cal=read('calibration.json')
 for i,r in enumerate(rows):
  assert r['i']==i and r['group']==('test' if i<360 else 'replica') and r['gold'] in list('ABCD')
  if '--source' in sys.argv:
   assert src[i]['gold']==r['gold'] and src[i]['subject']==r['subject']
  m=methods.copy();random.Random(420019+i).shuffle(m);assert r['order']==m
  assert r['identity_error']==(None if i%10 else 0.)
  alpha=r['alpha'];assert alpha==POWERS[np.argmax(r['forecast'])] and r['forecast'][0]==0
  assert (r['downstream_norm']>0)==(alpha!=0)
  assert len(r['trace'])==4
  previous=None
  for j,trace in enumerate(r['trace']):
   assert trace['depth']==(j+3)*4
   paths=np.array(trace['paths']);weight=np.array(trace['weights'])
   assert paths.shape==(6,3) and np.allclose(np.linalg.norm(paths,axis=1),1,atol=.0002)
   assert np.all(weight>0) and np.isclose(weight.sum(),1)
   core=weight@paths
   if previous is not None:core=.75*core+.25*previous
   assert np.allclose(core,trace['core'],atol=1e-6) and np.allclose(core@B.T,trace['votes'],atol=1e-6)
   previous=core
  p=r['predictions']
  if alpha==0:assert p['prism']['z']==p['base']['z']
  if alpha==1:assert p['prism']['z']==p['full']['z']
  assert int(tab[i]['csv_index'])==r['row'] and tab[i]['gold']==r['gold']
  for k in methods:
   v=p[k]
   assert v['pick']==tab[i][k]=='ABCD'[np.argmax(v['z'])]
   assert len(v['z'])==4 and np.isfinite(v['z']).all() and v['ms']>0
   rel=np.array(v['relative'])
   expected=0 if k=='base' or (k=='prism' and alpha==0) else (1 if k=='single' else 4)
   assert ((rel>0)==(np.arange(4)<expected)).all() and rel.max()<=.028001
   if k in ('prism','base'):
    conf=score(float(soft(np.array(v['z'])).max()),cal[k])
    assert abs(conf-float(tab[i]['p_cal_prism' if k=='prism' else 'p_cal_base']))<1e-10
 result=read('results.json')
 for mode in methods:
  rec=result['main'][mode]
  correct=[v[mode]==v['gold'] for v in tab];base=[v['base']==v['gold'] for v in tab]
  assert rec['hits']==sum(correct) and rec['rate']==sum(correct)/720
  assert rec['gain']==sum(i and not j for i,j in zip(correct,base))
  assert rec['loss']==sum(j and not i for i,j in zip(correct,base))
  assert rec['changed']==sum(v[mode]!=v['base'] for v in tab)
  assert rec['gain']-rec['loss']==rec['hits']-rec['ref_hits']
  n=rec['gain']+rec['loss'];cut=min(rec['gain'],rec['loss'])
  assert math.isclose(rec['p'],min(1.,sum(2*math.comb(n,j)/2**n for j in range(cut+1))))
  if mode in ('base','prism'):
   est=[float(v['p_cal_prism' if mode=='prism' else 'p_cal_base']) for v in tab]
   stat=result['reliability'][mode]
   assert abs(stat['brier']-sum((a-b)**2 for a,b in zip(est,correct))/720)<1.e-10
   assert stat['at70']['n']==sum(a>=.7 for a in est)
 timing=read('timings.json');assert len(timing)==len(set(v['row'] for v in timing))==48
 case={v['row']:v for v in rows}
 assert sorted(Counter((case[v['row']]['group'],case[v['row']]['subject']) for v in timing).values())==[2]*24
 assert all(v['first']==('base' if i%2==0 else 'prism') and v['prism_match'] and v['base_match'] and v['base']>0 and v['prism']>0 for i,v in enumerate(timing))
 assert math.isclose(sum(v['base'] for v in timing)/48,result['time']['a'])
 assert math.isclose(sum(v['prism'] for v in timing)/48,result['time']['b'])
 order=read('order_check.json')
 op=read('order_plan.json')
 assert digest('order42.py')==op['script'] and op['primary']==digest('freeze.json')
 assert len(set(op['rows']))==48
 assert op['rows']==[a['row'] for a in order['records']]
 for k in ['base','prism']:
  for r in order['records']:
   d=r[k];assert r['gold']==case[r['row']]['gold']
   assert d['before']==case[r['row']]['predictions'][k]['pick']
   assert d['content']=='BCDA'[np.argmax(d['z'])] and d['letter']=='ABCD'[np.argmax(d['z'])]
  t=order['stats'][k]
  assert t['consistent']==sum(a[k]['content']==a[k]['before'] for a in order['records'])
  assert t['new']==sum(a[k]['content']==a['gold'] for a in order['records'])
  assert t['new']==t['old']+t['won']-t['lost'] and t['both']==t['old']-t['lost']
 counts=dict(position_pairs=48,held=len(rows),conditions=len(methods),choices=len(rows)*len(methods),neutral=sum(r['identity_error']==0 for r in rows),timed_pairs=len(timing),rotations=24,recorded_centres=sum(len(r['trace']) for r in rows),freeze=digest('freeze.json'),records=digest('held.jsonl'))
 print(counts,'source check','--source' in sys.argv)
 if '--save' in sys.argv:save('verified.json',dict(**counts,source_checked='--source' in sys.argv))
if __name__=='__main__':main()
