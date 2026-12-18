// Local artifact only, no existing user profile, no network.
const {chromium}=require('playwright'),{pathToFileURL}=require('node:url'),assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true});
 try{
  const page=await browser.newPage({offline:true,viewport:{width:1280,height:800}});
  const errors=[];page.on('pageerror',e=>errors.push(String(e)));
  await page.goto(pathToFileURL(process.argv[2]).href);
  assert.equal(await page.locator('article').count(),10);
  assert.equal(await page.locator('#pairs option').count(),23);
  assert.equal(await page.locator('#person option').count(),141);
  assert.match(await page.locator('section').first().innerText(),/3812\]你做错了/);
  assert.match(await page.locator('section').last().innerText(),/3812\]你做对了/);
  await page.locator('#err').click();
  assert.equal(await page.locator('article').count(),5);
  assert.match(await page.locator('section').innerText(),/去减 62/);
  await page.setViewportSize({width:380,height:842});
  await page.locator('#eg').click();
  assert.equal(await page.locator('section').count(),2);
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=380));
  assert.deepEqual(errors,[]);
  console.log('OK: paired originals, single record, 22 pairs, 140 people, 380px mobile.');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
