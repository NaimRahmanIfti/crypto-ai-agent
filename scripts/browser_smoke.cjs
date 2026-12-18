// Run against scripts/browser_fixture.py, never a user's authenticated instance.
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const fs = require('node:fs');
const output = process.env.BROWSER_OUTPUT || 'reports/upgrade';
fs.mkdirSync(output, {recursive:true});
(async () => {
  const browser = await chromium.launch({headless:true, executablePath:process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'});
  const context = await browser.newContext({viewport:{width:1440,height:1000}, reducedMotion:'reduce'});
  const page = await context.newPage();
  const errors=[], failures=[], checks=[];
  page.on('pageerror', e=>errors.push(e.message));
  page.on('response', r=>{ if(r.status()>=400 && !(r.status()===502 && r.headers()['x-test-outage']==='stock-history')) failures.push({url:r.url(),status:r.status()}); });
  await page.goto('http://localhost:8765/login');
  await page.fill('#email','audit@example.test');
  await page.fill('#password','Temporary browser test 2026!');
  await page.click('#submit');
  await page.waitForSelector('.welcome', {timeout:30000});
  await page.waitForFunction(()=>document.querySelector('#price')?.textContent.match(/[0-9]/), {timeout:120000});
  checks.push('Crypto analysis rendered');
  await page.waitForFunction(()=>document.querySelector('#liquidityEvidence')?.textContent.includes('Relative volume'));
  await page.waitForFunction(()=>Number(document.querySelector('#candles')?.dataset.annotationCount)>=2);
  await page.click('[data-chart-action="evidence"]');
  if(await page.getAttribute('#candles','data-annotation-count') !== '0') throw Error('Evidence toggle did not hide levels');
  await page.click('[data-chart-action="evidence"]');
  checks.push('Liquidity panel and prior-range annotations rendered; toggle hides and restores levels');
  const chart = page.locator('#candles');
  await page.waitForFunction(()=>Number(document.querySelector('#candles')?.dataset.visibleCount)>0);
  const before = Number(await chart.getAttribute('data-visible-count'));
  await page.click('[data-chart-action="in"]');
  if(Number(await chart.getAttribute('data-visible-count')) >= before) throw Error('Chart zoom did not change viewport');
  const start = Number(await chart.getAttribute('data-visible-start'));
  await page.click('[data-chart-action="left"]');
  if(Number(await chart.getAttribute('data-visible-start')) >= start) throw Error('Chart pan did not move backwards');
  await page.click('[data-chart-action="ema20"]');
  if(await page.getAttribute('[data-chart-action="ema20"]','aria-pressed') !== 'false') throw Error('EMA toggle failed');
  await page.click('[data-chart-action="ruler"]');
  const box = await chart.boundingBox();
  await page.mouse.click(box.x+80,box.y+70);
  await page.mouse.click(box.x+180,box.y+110);
  await page.screenshot({path:output+'/chart-ruler.png'});
  await page.click('[data-chart-action="clear"]');
  await chart.focus();
  await page.keyboard.press('Home');
  if(Number(await chart.getAttribute('data-visible-count')) !== before) throw Error('Keyboard reset failed');
  checks.push('Chart zoom, pan, EMA toggle, ruler clicks and keyboard reset exercised');
  for(const endpoint of ['/api/feeds','/api/forward','/api/news/evidence']) {
    const response=await page.request.get('http://localhost:8765'+endpoint);
    if(!response.ok()) throw Error(endpoint+' failed '+response.status());
  }
  checks.push('Feed, forward-validation and news-evidence APIs returned successfully');
  await page.screenshot({path:output+'/desktop.png',fullPage:true});
  for (const view of ['why','lab','record','timeframes','paper']) {
    await page.click(`button[data-view="${view}"]`);
    await page.waitForTimeout(1500);
    checks.push(view+' view opened');
    if(view==='lab') { await page.waitForFunction(()=>document.querySelector('#btStats').textContent.includes('Sharpe'));
      await page.waitForFunction(()=>document.querySelector('#regimeNote').textContent.includes('EMA'));
      await page.screenshot({path:output+'/model-lab.png',fullPage:true}); }
    if(view==='record') {
      await page.waitForFunction(()=>document.querySelectorAll('#confidenceAudit tbody tr').length === 3);
      await page.waitForFunction(()=>document.querySelector('#swingReview').textContent.includes('Active weights stay fixed'));
      checks.push('Fixed weights explained in Track record');
      checks.push('Historical confidence filters rendered');
    }
    if(view==='paper') await page.screenshot({path:output+'/paper-view.png',fullPage:true});
  }
  await page.waitForFunction(()=>document.querySelector('#paperKpis')?.children.length>0);
  await page.waitForSelector('#paperRiskStatus');
  checks.push('Paper entry risk status rendered');
  checks.push('Paper stats rendered');
  await page.waitForSelector('#ackScan:visible');
  const acknowledged = page.waitForResponse(r=>r.url().endsWith('/api/paper/acknowledge') && r.ok());
  await page.click('#ackScan');
  await acknowledged;
  await page.waitForSelector('#scanReview', {state:'hidden'});
  checks.push('Interrupted scan pauses entries and can be acknowledged');
  await page.waitForFunction(()=>document.querySelector('#paperTag').textContent.includes('Scheduler paused'));
  if(await page.isChecked('#paperAuto')) throw Error('Fresh account has auto entry enabled');
  for (const value of [true, false]) {
    const saved = page.waitForResponse(r=>r.url().endsWith('/api/paper/auto') && r.status()===200);
    await page.setChecked('#paperAuto', value);
    if ((await (await saved).json()).auto !== value) throw Error('Wrong auto setting saved');
    await page.waitForFunction(on=>document.querySelector('#paperTag').textContent.includes('Auto setting '+on), value?'on':'off');
  }
  checks.push('Fresh account defaults off and round-trips preferences while scheduler is paused');
  const stockResponse = page.waitForResponse(r=>r.url().includes('/api/analyze?')&&r.url().includes('asset=stock')&&r.status()===200,{timeout:120000});
  await page.click('#assetSeg [data-asset="stock"]');
  await page.click('button[data-view="overview"]');
  await stockResponse;
  await page.waitForTimeout(1000);
  checks.push('Stock analysis returned and rendered');
  await page.waitForFunction(()=>document.querySelector('#liquidityEvidence')?.textContent.includes('Decision'));
  // Reproduce an outage while switching symbols, then recover in Model lab.
  await page.route(url=>url.pathname==='/api/analyze' && url.searchParams.get('symbol')==='GOOGL',
    route=>route.fulfill({status:502,headers:{'x-test-outage':'stock-history'},json:{error:'History unavailable HTTP 429'}}), {times:1});
  await page.click('#symbols [data-s="GOOGL"]');
  await page.waitForSelector('#analysisNotice:visible');
  for (const view of ['why','lab']) {
    await page.click('button[data-view="'+view+'"]');
    await page.waitForSelector('#retryAnalysis:visible');
    if (await page.locator('#whyTakeaways > *, #btStats tr, #replayTable tbody tr td:nth-child(2)').count())
      throw Error('Previous market data survived an outage');
  }
  await page.click('#retryAnalysis');
  await page.waitForFunction(()=>document.querySelector('#analysisNotice').hidden &&
    document.querySelector('#btStats').textContent.includes('Sharpe') &&
    document.querySelector('#summary').textContent.length>30 &&
    document.querySelector('#replayTable tbody tr td:nth-child(2)'));
  checks.push('Stock outage clears stale results and retry restores Why, lab and replay');
  await page.click('button[data-view="overview"]');
  await page.waitForSelector('#candles:visible');
  // Deterministic renderer-only scenario: no trading performance claims.
  await page.evaluate(async()=>{
    const {candleChart}=await import('/chart-tools.js?v=2');
    const t=Math.floor(Date.now()/1000)-21*3600;
    const bars=Array.from({length:21},(_,i)=>({t:t+i*3600,o:100,h:102,l:98,c:100,v:100}));
    bars[20]={...bars[20],l:97,c:99,v:200};
    candleChart(document.querySelector('#candles'),bars,[],null,'annotation-fixture',{
      status:'REVIEW', direction:'LONG research',candle_time:bars[20].t,reference_start:bars[0].t,
      levels:{prior_high:102,prior_low:98},invalidation:97});
  });
  if(await chart.getAttribute('data-annotation-count') !== '4') throw Error('Sweep marker/invalidation annotation missing');
  await page.locator('.chart-card:has(#candles)').screenshot({path:output+'/sweep-annotations.png'});
  checks.push('Synthetic renderer fixture draws range, invalidation and sweep marker');
  await page.setViewportSize({width:390,height:844});
  await page.waitForTimeout(500);
  // Only the feed panel gets a simulated outage. The rest of the demo uses its normal APIs.
  await page.route('**/api/feeds', route=>route.fulfill({json:{enabled:true,sources:{
    'coinbase-stream': {connected:false, stale:true, age_seconds:45, latency_ms:77,
                        reconnects:3, rejected:2, gaps:1, error:'Connection lost'}
  }}}));
  await page.evaluate(()=>window.dispatchEvent(new Event('online')));
  await page.waitForFunction(()=>document.querySelector('#feedHealth').textContent.includes('0 of 1'));
  await page.click('.feed-health summary');
  const panel=await page.innerText('#feedSources');
  for (const value of ['Disconnected','Stale','Connection lost','45 s','77 ms','Reconnects','Rejected','Gaps']) {
    if (!panel.includes(value)) throw Error('Missing feed warning or metric '+value);
  }
  checks.push('Disconnected source, staleness, latency and recovery counters shown at mobile width');
  const overflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+2);
  await page.screenshot({path:output+'/mobile.png',fullPage:true});
  await page.unroute('**/api/feeds');
  // Expire one synthetic response, while motion is reduced and the 3D scene is absent.
  await page.addInitScript(() => {
    new MutationObserver(() => {
      if (document.querySelector('#meta')?.textContent.includes('Previous analysis expired'))
        window.expiredAction = document.querySelector('#action').textContent;
    }).observe(document,{childList:true, subtree:true});
  });
  await page.route(url=>url.pathname==='/api/analyze', async route => {
    const response = await route.fetch({timeout:120000});
    const data = await response.json();
    await route.fulfill({status:200,json:{...data, valid_until:1}});
  }, {times:1});
  await page.reload();
  await page.waitForFunction(()=>window.expiredAction?.startsWith('WAIT'), null, {timeout:45000});
  await page.waitForFunction(()=>document.querySelector('#meta')?.textContent.includes('newest closed candle'), null, {timeout:45000});
  checks.push('Expired signal enters WAIT then reloads with reduced motion');
  await page.emulateMedia({reducedMotion:'no-preference'});
  await page.reload();
  await page.waitForFunction(()=>document.querySelector('#bg3d').width > 300, {timeout:20000});
  checks.push('Local 3D module initialized with motion enabled');
  const result={mode:'synthetic isolated fixture; no profitability evidence',checks,errors,failures,mobileOverflow:overflow};
  fs.writeFileSync(output+'/browser.json',JSON.stringify(result,null,2));
  console.log(JSON.stringify(result));
  await browser.close();
  if(errors.length||failures.length||overflow) process.exitCode=1;
})().catch(e=>{console.error(e);process.exit(1)});
