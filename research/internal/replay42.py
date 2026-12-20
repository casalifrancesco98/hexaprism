"""Create a fresh experiment directory. The supplied results stay untouched."""
from pathlib import Path
import shutil,subprocess,sys,os,argparse
from protocol42 import ROOT,read,digest,local_path
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('folder',type=Path)
 ap.add_argument('--train',action='store_true',help='Retrain adapter weights on development data')
 args=ap.parse_args()
 target=args.folder.resolve()
 if target.exists():raise FileExistsError('Choose a new folder for the replication')
 for name,h in read('freeze.json').items():
  if digest(name)!=h:raise RuntimeError('File changed '+name)
 target.mkdir(parents=True)
 for pattern in ['*.py','*.js','template42.html','it.csv','requirements.txt','split.json','extra_plan.json','ids.json','plan.json']:
  for p in ROOT.glob(pattern):shutil.copy2(p,target/p.name)
 if not args.train:
  for name in ['freeze.json','gate_fit.json','calibration.json','rotation.json','controller_dev.json','secondary.json']:
   shutil.copy2(ROOT/name,target/name)
  shutil.copytree(ROOT/'weights',target/'weights')
 env=dict(os.environ,HEX_LARGE=str(local_path('large').resolve()),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUTF8='1')
 def call(*args):
  subprocess.run([sys.executable,'-u',*args],cwd=target,check=True,env=env)
 if args.train:
  call('cache42.py','--fit');call('train42.py')
  call('cache42.py');call('gate42.py');call('forecast42.py')
  call('-c','from held42 import lock;lock()')
  call('aux42.py')
 call('held42.py');call('time42.py');call('stats42.py')
 call('order42.py','--plan');call('order42.py')
 call('verify42.py','--source','--save');call('build42.py')
 print(target/'Internal_Study.html')
if __name__=='__main__':main()
