// Browser input timestamp → canvas draw submission. This cannot measure
// physical keyboard scan time, monitor scanout, or the user's reaction time.
import {chromium} from 'playwright-core'
import {strict as assert} from 'node:assert'

const url=process.env.URL??'http://127.0.0.1:4189/'
const executablePath=process.env.CHROME??'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
const browser=await chromium.launch({executablePath,headless:true,args:['--enable-gpu','--mute-audio']})
try{
  const page=await browser.newPage({viewport:{width:1920,height:1243},deviceScaleFactor:2})
  await page.goto(url)
  await page.locator('#play:enabled').waitFor()
  await page.locator('[data-action=mods]').click()
  await page.getByLabel('No Fail',{exact:true}).check()
  await page.getByText('Done',{exact:true}).click()
  await page.locator('.level').last().click()
  await page.locator('#play:enabled').waitFor()
  await page.click('#play')
  await page.waitForSelector('#game:visible')
  await page.evaluate(()=>{
    const ctx=document.getElementById('field').getContext('2d')
    const paint=ctx.fillRect.bind(ctx)
    const lane=ctx.canvas.width/ctx.getTransform().a/4
    const active=new Array(4)
    const samples=[]
    let events=0
    const start=e=>{
      const i=['KeyA','KeyS','KeyK','KeyL'].indexOf(e.code)
      if(i<0)return
      events++
      active[i]={time:e.timeStamp,entered:performance.now()}
    }
    window.addEventListener('keydown',start,true)
    window.addEventListener('keyup',start,true)
    ctx.fillRect=(x,y,w,h)=>{
      paint(x,y,w,h)
      // The first rectangle of the built-in Bar receptor spans its full height.
      if(Math.abs(w-(lane-2))>.01||Math.abs(h-lane*277/256)>.01)return
      const i=Math.floor(x/lane)
      const pending=active[i]
      if(!pending)return
      const now=performance.now()
      samples.push([now-pending.time,now-pending.entered])
      active[i]=null
    }
    window.reportInput=()=>{
      const latency=i=>{
        const values=samples.map(v=>v[i]).sort((a,b)=>a-b)
        const percentile=p=>+values[Math.floor((values.length-1)*p)].toFixed(3)
        return {p50:percentile(.5),p95:percentile(.95),p99:percentile(.99),max:percentile(1)}
      }
      return {events,submitted:samples.length,fromBrowserMs:latency(0),fromListenerMs:latency(1)}
    }
  })
  const keys=['a','s','k','l','s','k','a','l']
  for(let i=0;i<128;i++){
    await page.keyboard.press(keys[i%keys.length],{delay:37+i%4*3})
    await page.waitForTimeout(41+(i*7)%27)
  }
  const result=await page.evaluate(()=>window.reportInput())
  console.log('Chrome',browser.version(),JSON.stringify(result))
  assert.equal(result.events,256)
  assert.equal(result.submitted,result.events)
}finally{await browser.close()}
