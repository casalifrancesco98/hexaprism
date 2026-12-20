"""Browser QA for the offline report and optional local engine."""
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
import sys,os,json,threading
ROOT=Path(__file__).resolve().parent
def test():
 live='--live' in sys.argv
 qa=Path(os.environ['QA_DIR']) if 'QA_DIR' in os.environ else None
 with sync_playwright() as pw:
  browser=pw.chromium.launch(headless=True,executable_path=os.environ.get('CHROMIUM_PATH'))
  page=browser.new_page(viewport={'width':1366,'height':920})
  issues=[];page.on('pageerror',lambda err:issues.append(str(err)))
  page.set_default_timeout(12000)
  page.goto((ROOT/'Internal_Study.html').as_uri())
  if issues:raise ValueError(issues)
  assert page.locator('#controls tr').count()==5
  assert page.locator('#subjects tr').count()==12
  assert page.locator('#follow tr').count()==4
  if qa:page.screenshot(path=str(qa/'results42.png'),full_page=True)
  page.click('#browse')
  if qa:page.screenshot(path=str(qa/'prism42.png'),full_page=True)
  out=page.evaluate("""()=>{
    let n=0,c=0;
    for(const f of ['gain','loss','same','change','any']){
     $('type').value=f;filter();
     if(f==='gain'&&list.length!==b.gain)throw Error('wins')
     if(f==='loss'&&list.length!==b.loss)throw Error('loss')
     if(f==='change'&&list.length!==b.changed)throw Error('changes')
    }
    for(let i=0;i<list.length;i++){
     idx=i;inspect();n++;
     if($('case').textContent!=='Case '+(i+1)||$('probs').innerText.includes('NaN'))throw Error('invalid')
     if(letter(soft(row.prism))===row.gold)c++
    }
    return [n,c];
  }""")
  assert out==[720,json.loads((ROOT/'results.json').read_text())['main']['prism']['hits']]
  for k in ['loss','gain','any']:
   page.select_option('#type',k)
   if page.is_enabled('#next'):page.click('#next');page.click('#prev')
  page.select_option('#topic','all')
  page.select_option('#type','on')
  for j in range(4):page.locator('#stages button').nth(j).click()
  for i in range(6):page.locator('#faces button').nth(i).click()
  page.click('[data-tab=trust]')
  for k in ['prism','aug','base']:
   page.select_option('#predictor',k)
   for cut in [0,100,70]:
    page.locator('#cut').evaluate('(e,n)=>{e.value=n;e.dispatchEvent(new Event("input"))}',cut)
    assert 'NaN' not in page.locator('#selected').inner_text()
  assert page.locator('#bins tr').count()==5
  if qa:page.screenshot(path=str(qa/'risk42.png'),full_page=True)
  page.set_viewport_size({'width':390,'height':844})
  for tab in ['results','inside','trust','local']:
   page.click('[data-tab='+tab+']')
   assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'),tab
   if qa:page.screenshot(path=str(qa/(tab+'mobile42.png')),full_page=True)
  assert page.is_disabled('#go')
  if live:
   from runtime import create_server
   server=create_server()
   thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
   try:
    url='http://'+server.hostport
    page.goto(url+'/')
    assert page.request.post(url+'/infer',data={}).status==403
    if (ROOT/'it.csv').exists():
     page.click('[data-tab=inside]')
     expect(page.locator('#original')).to_be_visible()
     page.click('#copyCase')
     assert page.locator('#q').input_value()
     page.click('#go')
     expect(page.locator('#go')).to_be_enabled(timeout=60000)
     assert page.locator('#livebars .track').count()==8
     observed=page.locator('#answer').inner_text()
     original=page.evaluate("()=>[letter(row.base),letter(row.prism)]")
     assert observed.replace(' ','').startswith('Qwen'+original[0]) and observed.endswith(original[1]),(observed,original)
     print('Case replay',page.locator('#answer').inner_text(),flush=True)
     page.goto(url+'/')
    page.click('[data-tab=local]')
    page.set_viewport_size({'width':1366,'height':900})
    for k in ['prism','single','fixed','full']:
     page.select_option('#variant',k)
     page.click('#go')
     expect(page.locator('#go')).to_be_enabled(timeout=60000)
     print(k,page.locator('#answer').inner_text(),flush=True)
     assert page.locator('#livebars .track').count()==8
     if k=='prism' and qa:page.screenshot(path=str(qa/'live42.png'),full_page=True)
    page.click('#reset');page.click('#go')
    expect(page.locator('#go')).to_be_enabled()
    assert 'four options' in page.locator('#answer').inner_text()
   finally:server.shutdown();server.engine.close();server.server_close()
  assert not issues,issues
  print('UI OK',out,'live',live,flush=True)
  browser.close()
if __name__=='__main__':test()

