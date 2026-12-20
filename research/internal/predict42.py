"""One pass per question, using the original Qwen prompt. Read one JSON record per line."""
import argparse,json,sys
from models import Local,prompt,probabilities,ROOT
from protocol42 import digest,read
from policy import score
class Predictor:
 def __init__(self,mode='base',threshold=.7):
  if mode not in ('base','prism','observe') or not 0<=threshold<=1:raise ValueError('Invalid configuration')
  for name,h in read('freeze.json').items():
   if digest(name)!=h:raise RuntimeError('File changed '+name)
  self.mode=mode;self.threshold=threshold
  self.cal=read('calibration.json');self.prefix=[]
  self.ops=None;self.core=None
  if mode=='base':
   self.model=Local('large')
  else:
   from inside42 import Prism
   from prism42 import Route,load_weights
   self.core=Prism();self.model=self.core.m
   self.ops=Route(load_weights('prism'),load_weights('gate'),power=0 if mode=='observe' else None,visits=1 if mode=='observe' else 4,trace=mode=='observe')
   self.secondary=read('secondary.json')
 def close(self):
  self.model.close()
 def plain(self,q,options):
  net=self.model.net
  def tokenize(s):return net.tokenize(s.encode('utf8'),add_bos=False,special=True)
  full=prompt(q,options);ids=tokenize(full)
  marker='<|im_start|>user\n'
  if not self.prefix:
   self.prefix=tokenize(full[:full.index(marker)+len(marker)])[:-1]
   net.eval(self.prefix)
  n=len(self.prefix)
  if ids[:n]!=self.prefix or not 0<len(ids)-n-1<510:raise ValueError('Input does not match the test format')
  net.n_tokens=n
  net.eval(ids[n:-1]);net.eval(ids[-1:])
  z=net._ctx.get_logits()
  return [float(z[i]) for i in self.model.ids]
 def predict(self,q,options):
  if not isinstance(q,str) or not isinstance(options,list) or len(options)!=4 or not all(isinstance(s,str) and s.strip() for s in [q,*options]):raise ValueError('Enter a question and four options')
  q=q.strip();options=[s.strip() for s in options]
  if len(set(options))<4:raise ValueError('Duplicate options')
  if self.core:
   self.core.prepare(q,options);z=self.core.finish(self.ops).tolist()
  else:z=self.plain(q,options)
  p=probabilities(z);answer='ABCD'[p.index(max(p))]
  if self.mode=='observe':
   from aux42 import estimate
   confidence=estimate(z,self.ops.history[0]['votes'],self.secondary)
  else:confidence=score(max(p),self.cal[self.mode])
  return dict(answer=answer,confidence=confidence,review=confidence<self.threshold,mode=self.mode,alpha=self.ops.alpha if self.ops else 0.,probabilities=p)
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--mode',choices=('base','prism','observe'),default='base')
 ap.add_argument('--threshold',type=float,default=.7)
 args=ap.parse_args()
 model=Predictor(args.mode,args.threshold)
 try:
  for line in sys.stdin:
   if not line.strip():continue
   data=json.loads(line)
   print(json.dumps(model.predict(data['q'],data['options']),allow_nan=False),flush=True)
 finally:model.close()
if __name__=='__main__':main()
