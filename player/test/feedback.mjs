// Compare the entire highway above the receptors before, during and after a press.
import {chromium} from 'playwright-core'
import {strict as assert} from 'node:assert'
const executablePath=process.env.CHROME??'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
const browser=await chromium.launch({executablePath,headless:true,args:['--enable-gpu','--mute-audio']})
try{
  const page=await browser.newPage({viewport:{width:1440,height:840},deviceScaleFactor:2})
  await page.goto(process.env.URL??'http://127.0.0.1:4189/')
  await page.locator('#play:enabled').waitFor()
  await page.evaluate(()=>document.fonts.ready)
  await page.click('#play')
  await page.waitForSelector('#game:visible')
  await page.waitForTimeout(300)
  const frame=()=>page.evaluate(()=>{
    const canvas=document.getElementById('field')
    const ctx=canvas.getContext('2d')
    const y=Math.floor(canvas.height*.875)
    const lane=ctx.getImageData(0,0,canvas.width,y).data
    const base=ctx.getImageData(0,Math.ceil(canvas.height*.9),canvas.width,8).data
    const sums=[0,0,0,0]
    for(let i=0;i<base.length;i+=4)sums[Math.floor((i/4%canvas.width)*4/canvas.width)]+=base[i]+base[i+1]+base[i+2]
    let changed=0,maxDelta=0
    if(window.reference){
      for(let i=0;i<lane.length;i+=4){
        const d=Math.max(Math.abs(lane[i]-window.reference[i]),Math.abs(lane[i+1]-window.reference[i+1]),Math.abs(lane[i+2]-window.reference[i+2]))
        maxDelta=Math.max(maxDelta,d)
        if(d>0)changed++
      }
    }
    if(!window.reference)window.reference=lane
    return {changed,sums,area:lane.length/4,maxDelta,pixel:lane.slice(0,4).join()}
  })
  // Warm up Chrome's canvas readback path before taking the reference.
  await frame()
  await page.waitForTimeout(100)
  await page.evaluate(()=>{window.reference=null})
  const before=await frame()
  for(const [index,key] of ['a','s','k','l'].entries()){
    await page.keyboard.down(key)
    await page.waitForTimeout(70)
    const held=await frame()
    if(index===1&&process.env.SHOTS)await page.screenshot({path:process.env.SHOTS+'/held.png'})
    await page.keyboard.up(key)
    await page.waitForTimeout(45)
    const released=await frame()
    console.log(JSON.stringify({before,held,released}))
    assert.equal(held.changed,0)
    assert.equal(released.changed,0)
    assert.deepEqual(released.sums,before.sums)
    assert.ok(held.sums[index]>before.sums[index])
    console.log(key,held.area,'pixels checked,',held.changed,'lane changes, receptor responded')
  }
  console.log('PASS',browser.version())
}finally{await browser.close()}
