// Check timing through the UI on a real Mapgen pack, using Chrome keyboard events.
import {chromium} from 'playwright-core'
import {strict as assert} from 'node:assert'
import {unzipSync,strFromU8} from 'fflate'
import {parse} from 'yaml'
const url=process.env.URL??'http://127.0.0.1:4189/'
const executablePath=process.env.CHROME??'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
const browser=await chromium.launch({executablePath,headless:true,args:['--enable-gpu','--mute-audio']})
try{
  const page=await browser.newPage({viewport:{width:1440,height:840},deviceScaleFactor:2})
  await page.addInitScript(()=>{
    const native=AudioBufferSourceNode.prototype.start
    AudioBufferSourceNode.prototype.start=function(when,offset,...args){
      if(this.buffer.duration>1){
        window.start=(when-offset)*1000
        window.ctx=this.context
      }
      return native.call(this,when,offset,...args)
    }
    const now=()=>{
      const ts=ctx.getOutputTimestamp()
      return ts.contextTime*1000+performance.now()-ts.performanceTime-window.start
    }
    window.errors=[]
    window.getSongTime=now
    window.addEventListener('keydown',e=>{if(window.ctx)window.errors.push([e.code,now(),e.timeStamp,performance.now()-e.timeStamp])})
  })
  await page.goto(url)
  await page.locator('#play:enabled').waitFor()
  // Follow the current chart, including chords and hold releases, on every refresh.
  const [song]=await (await page.request.get(new URL('catalog.json',url).href)).json()
  const data=await (await page.request.get(new URL(song.url,url).href)).body()
  const maps=unzipSync(data,{filter:f=>f.name.endsWith('.qua')})
  const chart=Object.values(maps).map(bytes=>parse(strFromU8(bytes))).find(c=>c.DifficultyName==='Normal (12)')
  const end=chart.HitObjects[7].StartTime+45
  const pattern=chart.HitObjects.filter(n=>n.StartTime<=end).flatMap(n=>{
    const key='askl'[n.Lane-1]
    return [[n.StartTime,key,'down'],[n.EndTime??n.StartTime+30,key,'up']]
  }).filter(([t])=>t<=end).sort((a,b)=>a[0]-b[0])
  await page.click('#play')
  await page.waitForFunction(()=>window.ctx?.state==='running')
  await page.waitForTimeout(1400)
  const stats=await page.evaluate(async()=>{
    const offsets=[],gap=[]
    const start=performance.now()
    while(performance.now()-start<1000){
      const stamp=ctx.getOutputTimestamp()
      offsets.push(ctx.currentTime*1000-(stamp.contextTime*1000+performance.now()-stamp.performanceTime))
      const n=performance.now()
      await new Promise(r=>requestAnimationFrame(r))
      gap.push(performance.now()-n)
    }
    offsets.sort((a,b)=>a-b)
    return {outputLatency:ctx.outputLatency,baseLatency:ctx.baseLatency,clockLead:offsets[Math.floor(offsets.length/2)],min:offsets[0],max:offsets.at(-1),frames:gap.length}
  })
  console.log('Audio and animation',stats)
  for(const [t,key,action] of pattern){
    const delay=t-await page.evaluate(()=>getSongTime())
    if(delay>0)await page.waitForTimeout(delay)
    await page.keyboard[action](key)
  }
  await page.waitForTimeout(45)
  const hits=await page.evaluate(()=>({count:document.getElementById('judgements').innerText,score:document.getElementById('points').innerText,keys:window.errors}))
  console.log(hits)
  const presses=pattern.filter(p=>p[2]==='down')
  assert.equal(hits.keys.length,presses.length)
  const skew=hits.keys.map((k,i)=>k[1]-presses[i][0])
  console.log('Keyboard errors vs output clock',skew)
  assert.ok(+hits.score>0)
  assert.equal(await page.locator('#judgements b').last().innerText(),'0')
  await page.keyboard.press('Escape')
  await page.waitForSelector('#paused:visible')
} finally {await browser.close()}
