"""Calibrazione indipendente dell'evento 'la prima scelta è corretta'."""
import math,json
from models import ROOT
def logodds(p):
 p=max(.250001,min(p,.999999))
 return math.log(p/(1-p))
def sigmoid(v):return 1/(1+math.exp(-max(-60,min(60,v))))
def fit(samples):
 # Two-parameter logistic recalibration, nonnegative slope with a small ridge penalty.
 import numpy as np
 pairs=list(samples);x=np.array([logodds(p) for p,y in pairs]);y=np.array([int(y) for p,y in pairs])
 mean=x.mean();scale=max(x.std(),.01)
 X=np.column_stack([np.ones(len(x)),(x-mean)/scale])
 w=np.zeros(2);ridge=np.diag([.01,2.])
 for _ in range(32):
  pred=1/(1+np.exp(-np.clip(X@w,-30,30)))
  step=np.linalg.solve((X.T*(pred*(1-pred)))@X+ridge,X.T@(pred-y)+ridge@w)
  w-=step;w[1]=max(0.,w[1])
 return dict(mean=float(mean),scale=float(scale),b=float(w[0]),m=float(w[1]),rate=float(y.mean()),n=len(pairs))
def score(conf,cal):
 return sigmoid(cal['b']+cal['m']*(logodds(conf)-cal['mean'])/cal['scale'])
def wilson(good,total):
 if not total:return [None,None]
 z=1.959964;x=good/total;c=z*z/total
 h=z*math.sqrt(x*(1-x)/total+c/(4*total))
 return [(x+c/2-h)/(1+c),(x+c/2+h)/(1+c)]
def evaluate(pairs,cal):
 n=len(pairs);good=sum(y for p,y in pairs)
 s=[(score(p,cal),y) for p,y in pairs]
 def subset(rows):
  n=len(rows);h=sum(y for p,y in rows)
  return dict(n=n,hits=h,p=sum(p for p,y in rows)/n if n else None,observed=h/n if n else None,ci=wilson(h,n))
 def brier(rows):return sum((p-y)**2 for p,y in rows)/len(rows)
 return dict(**subset(s),raw=sum(p for p,y in pairs)/n,brier=brier(s),raw_brier=brier(pairs),constant=brier([(cal['rate'],y) for p,y in pairs]),
  bins=[dict(low=a,high=b,**subset([(p,y) for p,y in s if a<=p<b])) for a,b in [(0,.4),(.4,.5),(.5,.6),(.6,.7),(.7,1.001)]],
  selective=[dict(cut=k,**subset([(p,y) for p,y in s if p>=k])) for k in [0,.45,.5,.55,.6,.65,.7,.75,.8,.9]])
