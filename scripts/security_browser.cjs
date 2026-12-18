// Self-contained synthetic fixture. Never connects to an existing account.
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const {spawn} = require('node:child_process');
const {once} = require('node:events');
const assert = require('node:assert/strict');
const fixture = spawn(process.env.PYTHON || 'python3',['-u','scripts/browser_fixture.py'],{
  env:{...process.env, PORT:'0',QUANT_PRIVATE_EXPORTS:'1',QUANT_PAPER_DSN_FILE:undefined,
    QUANT_PUBLIC_ORIGIN:'', ALLOWED_HOSTS:'localhost',SECURE_COOKIES:'0'},
  stdio:['ignore','pipe','inherit']
});
(async()=>{
  let browser;
  try {
    const [chunk] = await Promise.race([once(fixture.stdout,'data'), once(fixture,'exit').then(()=>{throw Error('Fixture exited before startup')})]);
    const port = chunk.toString().match(/FIXTURE_READY (\d+)/)?.[1];
    assert(port);
    const base='http://127.0.0.1:'+port;
    browser = await chromium.launch({headless:true, executablePath:process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'});
    const page = await browser.newPage({reducedMotion:'reduce',acceptDownloads:true});
    const errors=[];
    page.on('pageerror',err=>errors.push(err.message));
    await page.route('**/*', route=>new URL(route.request().url()).origin===base ? route.continue() : route.abort());
    await page.goto(base+'/login');
    const password='Temporary browser test 2026!';
    await page.fill('#email','audit@example.test');
    await page.fill('#password',password);
    await page.click('#submit');
    await page.click('#views [data-view="account"]');
    await page.fill('#exportPassword',password);
    const [download] = await Promise.all([page.waitForEvent('download'),page.click('#exportForm button')]);
    assert.equal(download.suggestedFilename(),'paper-trades.json');
    const payload=JSON.parse(require('node:fs').readFileSync(await download.path(),'utf8'));
    assert.deepEqual(payload,{schema:1,mode:'paper_only',trades:[]});
    await download.delete();
    assert.equal(await page.inputValue('#exportPassword'),'');
    await page.fill('#tfaStartPw',password);
    await page.click('#tfaStart button');
    await page.waitForSelector('#tfaCode');
    await page.click('#views [data-view="overview"]');
    assert.equal(await page.locator('#tfaBox code').count(),0);
    await page.setViewportSize({width:390,height:844});
    await page.click('#views [data-view="account"]');
    await page.waitForSelector('#exportPassword');
    assert(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth+1));
    assert.deepEqual(errors,[]);
    console.log('PASS local Chrome: sign-in, private JSON, credential clearing, MFA setup, mobile layout');
  } finally {
    fixture.kill('SIGINT');
    if(browser) await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
