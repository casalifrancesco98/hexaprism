"""Secondary observational question: can centre signals improve calibration on Qwen output?"""
from protocol42 import read,save,digest,ROOT
from prism42 import *
from policy import sigmoid,logodds
def variables(z,v):
 z=np.asarray(z);v=np.asarray(v)
 i=z.argmax()
 return np.array([logodds(float(soft(z).max())),v[i],float(v.argmax()==i),np.linalg.norm(v),np.sort(v)[-1]-np.sort(v)[-2]])
def estimate(z,v,p):
 x=(variables(z,v)-np.array(p['mean']))/p['sd']
 return sigmoid(float(x@np.array(p['coef'])+p['bias']))
def train():
 dev=read('controller_dev.json')
 x=np.stack([variables(r['logits'][0],r['features'][:4]) for r in dev])
 y=np.array([np.argmax(r['logits'][0])==r['gold'] for r in dev],float)
 m=x.mean(0);s=x.std(0)
 X=np.column_stack([np.ones(len(y)),(x-m)/s])
 w=np.zeros(X.shape[1]);reg=np.diag([.01,2,40,40,40,40])
 for _ in range(25):
  p=1/(1+np.exp(-X@w))
  w-=np.linalg.solve((X.T*(p*(1-p)))@X+reg,X.T@(p-y)+reg@w)
 save('secondary.json',dict(mean=m.tolist(),sd=s.tolist(),coef=w[1:].tolist(),bias=float(w[0]),script=digest('aux42.py'),primary=digest('freeze.json'),metric='exploratory paired binary Brier against recalibrated original Qwen at full coverage'))
if __name__=='__main__':train()
