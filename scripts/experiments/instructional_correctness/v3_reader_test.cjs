/** Offline rendering and link checks for authenticated local artifacts. */
const fs=require('node:fs'),path=require('node:path'),{pathToFileURL}=require('node:url');
const assert=require('node:assert/strict');
const {chromium}=require('playwright');
async function test(){
 const [dir,folder]=process.argv.slice(2),file=path.resolve(folder,'逐条核验.html');
 const browser=await chromium.launch({headless:true,executablePath:process.env.IC_BROWSER||undefined});
 try {
 const page=await browser.newPage({viewport:{width:1390,height:1020}});
 let errors=[],requests=[];
 page.on('pageerror',e=>errors.push(String(e)));
 page.on('request',r=>{if(!r.url().startsWith('file:'))requests.push(r.url())});
 await page.goto(pathToFileURL(file).href);await page.waitForSelector('#pane article',{timeout:6000});
 await page.screenshot({path:path.join(dir,'desktop.png')});
 assert((await page.locator('#pane').innerText()).includes('开发第 140 行'));
 assert.equal(await page.locator('#pane article').count(),2);
 assert((await page.locator('article.clean').textContent()).includes('事后复核等号两边'));
 await page.locator('#jump').fill('103');await page.locator('#go').click();
 const tied=await page.locator('article.raw').innerText();
 assert(tied.includes('完整历史有多个候选') && tied.includes('7234 秒') && tied.includes('5761 秒'));
 await page.getByRole('button',{name:/62.*卡外/}).click();
 await page.locator('#more summary').click();await page.locator('#archive').fill('[1291]');
 assert((await page.locator('#found').innerText()).includes('苹果'));
 assert.equal(await page.locator('#found .event').count(),1);
 await page.locator('#archive').fill('');assert.equal(await page.locator('#found .event').count(),199);
 await page.locator('#filter').selectOption('1');assert((await page.locator('#total').innerText()).includes('/ 13'));
 await page.locator('#jump').fill('87');await page.locator('#go').click();
 assert((await page.locator('#pane').innerText()).includes('118989'));
 await page.locator('#tabs button[data-view=track]').click();
 assert.equal(await page.locator('.round').count(),8);
 assert((await page.locator('article.clean .round').first().innerText()).includes('做错了'));
 assert((await page.locator('article.clean .round').last().innerText()).includes('把旧错题说成做对'));
 await page.screenshot({path:path.join(dir,'tracking.png')});
 assert((await page.locator('article.clean .round').first().innerText()).includes('位置 198'));
 for(const [i,n]of [[2,7],[3,12],[4,3],[5,9],[6,4],[7,2],[8,4],[9,3]]){
    await page.locator('#filter').selectOption(String(i));
    assert((await page.locator('#total').innerText()).endsWith('/ '+n+' 项'));
 }
 await page.locator('#search').fill('男生人数比女生');
 await page.getByRole('button',{name:/88.*第四轮改正/}).click();
 assert((await page.locator('article.clean .round').last().innerText()).includes('你没做对'));
 await page.locator('#tabs button[data-view=cal]').click();
 assert((await page.locator('#pane').innerText()).includes('3 - 3 - 3'));
 await page.locator('#filter').selectOption('1');
 assert((await page.locator('#total').innerText()).includes('/ 48'));
 await page.locator('#tabs button[data-view=probe]').click();
 assert((await page.locator('#total').innerText()).includes('/ 20'));
 await page.locator('#next').click();
 assert.equal((await page.locator('#jump').inputValue()),'2');
 const qa=await page.evaluate(()=>{
  let n=0,total=0,names=[],overflow=[];
  for(const which of ['e4','cal','probe','track']){
   init(which,1);
   const list=active();names.push(list.length);
   for(let i=0;i<list.length;i++){
    state.index=i;render(false);n++;
    if(which!=='probe'){
      const keys=which==='cal'?['cal']:['raw','clean'];
      const replies=which==='track'?keys.flatMap(k=>list[i].track[k].map(t=>t.reply)):keys.map(k=>list[i][k].reply);
      const texts=document.querySelectorAll('#pane article .reply');
      if(texts.length!==replies.length)throw Error('count '+i);
      for(let j=0;j<replies.length;j++){
       if(texts[j].textContent!==replies[j])throw Error('reply '+i);
       total++;
      }
      if(document.querySelectorAll('.grid .event').length!==list[i].card['原始历史位置'].length)throw Error('card '+i);
    }
    if(document.body.scrollWidth>innerWidth+1)overflow.push([which,i]);
   }
  }
  return {n,total,names,overflow};
 });
 assert.equal(qa.n,440);assert.equal(qa.total,1540);assert.deepEqual(qa.overflow,[]);
 await page.setViewportSize({width:390,height:844});
 await page.evaluate(()=>init('track',140));
 assert(await page.evaluate(()=>document.body.scrollWidth<=innerWidth+1));
 await page.evaluate(()=>init('e4',140));
 await page.screenshot({path:path.join(dir,'mobile.png')});
 const width=await page.evaluate(()=>[document.body.scrollWidth,innerWidth]);assert(width[0]<=width[1]+1);
 assert.deepEqual(errors,[]);assert.deepEqual(requests,[]);
 fs.writeFileSync(path.join(dir,'verified.json'),JSON.stringify({qa,width,errors,requests,renderer:browser.version()}));
 console.log(JSON.stringify(qa),width);
 } finally {await browser.close()}
}
test().catch(e=>{console.error(e);process.exitCode=1});
