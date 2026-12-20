from models import *
import json, csv, random, re
from benchmark_it import DIGEST, URL
SUBJECTS=['elementary_mathematics','high_school_mathematics','conceptual_physics','prehistory','philosophy','marketing','high_school_geography','world_religions','high_school_physics','sociology','college_mathematics','public_relations']
def read(p):return json.loads((ROOT/p).read_text(encoding='utf8'))
def save(p,obj):
 f=ROOT/p;tmp=f.with_suffix('.tmp')
 tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');tmp.replace(f)
def digest(p):
 with (ROOT/p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def norm(s):return re.sub(r'\s+',' ',s).strip().casefold()
def original():
 path=ROOT/'it.csv'
 if not path.exists():
  import urllib.request
  path.write_bytes(urllib.request.urlopen(URL,timeout=150).read())
 if digest(path)!=DIGEST:raise RuntimeError('CSV inatteso')
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dataset():
 src=original()
 def row(i):
  r=src[i];return dict(row=i,q=r['Question'].strip(),opts=[r[k].strip() for k in 'ABCD'],gold=r['Answer'],subject=r['Subject'])
 old=[row(a['row']) for a in read('split.json')]+[row(i) for i in read('extra_plan.json')['items']]
 seen={norm(r['q']) for r in old};assert len(seen)==1320
 guard=old[600:1080];rng=random.Random(420618)
 vals=[[],[]]
 for topic in SUBJECTS:
  seq=[]
  for i,s in enumerate(src):
   if s['Subject']!=topic:continue
   r=row(i);alltext=[r['q'],*r['opts']]
   if norm(r['q']) in seen or sum(map(len,alltext))>=340 or not all(alltext) or r['gold'] not in list('ABCD') or len(set(r['opts']))!=4 or '<|' in ''.join(alltext):continue
   seen.add(norm(r['q']));seq.append(r)
  if len(seq)<60:raise ValueError((topic,len(seq)))
  rng.shuffle(seq)
  for j in [0,1]:vals[j]+=seq[30*j:30*j+30]
 for v in vals:rng.shuffle(v)
 groups=dict(fit=old[:600],protect=guard[:360],validate=guard[360:],unused=old[1080:],test=vals[0],replica=vals[1])
 assert sum(len(v) for v in groups.values())==len({norm(r['q']) for v in groups.values() for r in v})==2040
 return groups
def ids(groups):
 return {g:[r['row'] for r in cases] for g,cases in groups.items()}
if __name__=='__main__':
 g=dataset();save('ids.json',ids(g));print({k:len(v) for k,v in g.items()},digest('ids.json'))
