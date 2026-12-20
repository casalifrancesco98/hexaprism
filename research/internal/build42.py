"""Build the standalone report for offline use."""
from stats42 import *
def main():
 results=read('results.json')
 assert results['main']['base']['n']==720 and results['time']['n']==48
 cases=[]
 with (ROOT/'comparisons.csv').open(encoding='utf-8-sig',newline='') as f:conf=list(csv.DictReader(f))
 for i,line in enumerate((ROOT/'held.jsonl').read_text(encoding='utf8').splitlines()):
  r=json.loads(line)
  item={k:r[k] for k in ('row','i','subject','gold','tokens','alpha')}
  for m in ['base','prism']:item[m]=r['predictions'][m]['z']
  item['rel']=r['predictions']['prism']['relative']
  item['steps']=[[round(v,7) for v in x['weights']] for x in r['trace']]
  assert int(conf[i]['csv_index'])==item['row']
  item['conf']=dict(base=float(conf[i]['p_cal_base']),prism=float(conf[i]['p_cal_prism']),aug=float(conf[i]['p_cal_base_center']))
  cases.append(item)
 assert len(cases)==720
 data=json.dumps(dict(results=results,cases=cases,order=read('order_check.json')['stats'],rotation=read('rotation.json')),separators=(',',':'),allow_nan=False)
 html=(ROOT/'template42.html').read_text(encoding='utf8').replace('__DATA__',data).replace('__SCRIPT__',(ROOT/'ui42.js').read_text(encoding='utf8'))
 (ROOT/'Internal_Study.html').write_text(html,encoding='utf8')
if __name__=='__main__':main()
