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
  page.on('response', r=>{ if(r.status()>=400) failures.push({url:r.url(),status:r.status()}); });
  await page.goto('http://localhost:8765/login');
  await page.fill('#email','audit@example.test');
  await page.fill('#password','Temporary browser test 2026!');
  await page.click('#submit');
  await page.waitForSelector('.welcome', {timeout:30000});
  await page.waitForFunction(()=>document.querySelector('#price')?.textContent.match(/[0-9]/), {timeout:120000});
  checks.push('Crypto analysis rendered');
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
  for (const view of ['why','lab','timeframes','paper']) {
    await page.click(`button[data-view="${view}"]`);
    await page.waitForTimeout(1500);
    checks.push(view+' view opened');
    if(view==='lab') { await page.waitForFunction(()=>document.querySelector('#btStats').textContent.includes('Sharpe')); await page.screenshot({path:output+'/model-lab.png',fullPage:true}); }
    if(view==='paper') await page.screenshot({path:output+'/paper-view.png',fullPage:true});
  }
  await page.waitForFunction(()=>document.querySelector('#paperKpis')?.children.length>0);
  checks.push('Paper stats rendered');
  const stockResponse = page.waitForResponse(r=>r.url().includes('/api/analyze?')&&r.url().includes('asset=stock')&&r.status()===200,{timeout:120000});
  await page.click('#assetSeg [data-asset="stock"]');
  await page.click('button[data-view="overview"]');
  await stockResponse;
  await page.waitForTimeout(1000);
  checks.push('Stock analysis returned and rendered');
  await page.setViewportSize({width:390,height:844});
  await page.waitForTimeout(500);
  const overflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+2);
  await page.screenshot({path:output+'/mobile.png',fullPage:true});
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
