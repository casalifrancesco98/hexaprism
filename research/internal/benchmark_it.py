"""Protocollo riproducibile, coorti stabilite prima della misura."""
from models import *
import csv, json,random
SUBJECTS=['elementary_mathematics','high_school_mathematics','electrical_engineering','conceptual_physics','high_school_geography','astronomy','logical_fallacies','philosophy','prehistory','world_religions','management','marketing']
URL='https://huggingface.co/datasets/openai/MMMLU/resolve/325a01dc3e173cac1578df94120499aaca2e2504/test/mmlu_IT-IT.csv'
DIGEST='42c59e0902f0915b0e172aaa7d2e8f3bbf91f469983e900bba7441082d859996'
def getrows():
 import urllib.request
 file=ROOT/'it.csv'
 if not file.exists():
  file.write_bytes(urllib.request.urlopen(URL,timeout=100).read())
 if not integrity(file,DIGEST):raise ValueError('Dataset inatteso')
 with file.open(encoding='utf-8-sig',newline='') as f:raw=list(csv.DictReader(f))
 rng=random.Random(4039);parts=[[],[]];used=set()
 for subject in SUBJECTS:
  seq=[]
  for i,r in enumerate(raw):
   fields=[r[k].strip() for k in ('Question',*'ABCD')]
   if r['Subject']!=subject or sum(map(len,fields))>=265 or not all(fields) or r['Answer'] not in list('ABCD') or len(set(fields[1:]))!=4 or fields[0] in used or '<|' in ''.join(fields):continue
   used.add(fields[0]);seq.append(dict(row=i,subject=subject,q=fields[0],choices=fields[1:],gold=r['Answer']))
  assert len(seq)>=30
  rng.shuffle(seq)
  for j,r in enumerate(seq[:30]):
   r['split']='cal' if j<10 else 'test'
   parts[j>=10].append(r)
 for p in parts:rng.shuffle(p)
 return sum(parts,[])
def run():
 rows=getrows();print('Casi',len(rows),flush=True)
 f=ROOT/'italiano.jsonl'
 if f.exists() and '--resume' not in sys.argv:raise FileExistsError('Salva altrove italiano.jsonl oppure usa --resume')
 done=[] if not f.exists() else [json.loads(v)['row'] for v in f.read_text().splitlines()]
 assert done==[r['row'] for r in rows[:len(done)]]
 models={k:Local(k) for k in MODELS}
 for m in models.values():m.pick('Quanto fa 1 + 1?',list('1234'))
 start=time.time()
 with f.open('a',encoding='utf8') as file:
  for i,r in enumerate(rows):
   if i<len(done):continue
   record={k:r[k] for k in ['row','subject','split','gold']}
   for k in (['small','large'] if i%2==0 else ['large','small']):
    record[k]=models[k].pick(r['q'],r['choices'])
   print(json.dumps(record),file=file,flush=True)
   if (i+1)%10==0 or i<4:print(i+1,round(time.time()-start,1),[round(record[k]['ms']) for k in MODELS],flush=True)
 for m in models.values():m.close()
if __name__=='__main__':run()
