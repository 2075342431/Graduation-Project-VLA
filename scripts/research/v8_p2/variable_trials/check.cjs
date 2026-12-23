const {chromium}=require('/home/kk/.npm/_npx/f0a362733743bae2/node_modules/playwright-core');
const {pathToFileURL}=require('url');
const assert=require('node:assert/strict');
(async()=>{
 const b=await chromium.launch({executablePath:'/home/kk/.cache/ms-playwright/chromium_headless_shell-1148/chrome-linux/headless_shell'});
 try{
const p=await b.newPage({viewport:{width:1280,height:1000}})
await p.context().setOffline(true)
const errors=[]
p.on('pageerror',e=>errors.push(e.message))
await p.goto(pathToFileURL('/home/kk/桌面/nav-vla/回放/P2收尾·四号通道与可变指令.html').href)
assert.equal(await p.locator('#trials button').count(),4)
for(let i=0;i<4;i++){
 await p.locator('#trials button').nth(i).click()
 await p.waitForFunction(()=>document.querySelector('#rgb').complete&&document.querySelector('#rgb').naturalWidth>0)
 assert.equal(await p.locator('#coverage tr').count(),2)
 await p.locator('#slider').evaluate(e=>{e.value=e.max;e.dispatchEvent(new Event('input'))})
}
assert.deepEqual(errors,[])
const requests=await p.locator('#cloud-panel button').filter({hasText:'跳到护停图像'}).count()
console.log('4 drives validated; cloud request blocks on last run:',requests)
}finally{await b.close()}
})()
