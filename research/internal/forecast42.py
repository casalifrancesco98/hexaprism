from protocol42 import read,save
from prism42 import *
import policy
def calibrate():
 g=load_weights('gate')
 dev=read('controller_dev.json')
 pairs={'base':[],'prism':[]}
 for r in dev:
  f=np.clip((np.array(r['features'])-g['m'])/g['scale'],-3,3)
  a=int((f@g['W']+g['c']).argmax())
  for mode,k in [('base',0),('prism',a)]:
   z=np.array(r['logits'][k])
   pairs[mode].append((float(soft(z).max()),int(z.argmax()==r['gold'])))
 save('calibration.json',{k:policy.fit(v) for k,v in pairs.items()})
if __name__=='__main__':calibrate()

