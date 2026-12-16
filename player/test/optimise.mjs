import {chromium} from 'playwright-core'
import {strict as assert} from 'node:assert'
const browser=await chromium.launch({executablePath:process.env.CHROME??'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true,args:['--enable-gpu','--mute-audio']})
try{
  const page=await browser.newPage({viewport:{width:1440,height:840}})
  const errors=[]
  page.on('pageerror',err=>errors.push(err.message))
  await page.addInitScript(()=>{
    const start=AudioBufferSourceNode.prototype.start
    AudioBufferSourceNode.prototype.start=function(at,...args){
      if(this.buffer.duration===6) {
        window.taps=this.context
        window.cues=at
      }
      return start.call(this,at,...args)
    }
  })
  const load=async()=>{
    await page.goto(process.env.URL??'http://127.0.0.1:4189/')
    await page.locator('#play:enabled').waitFor()
    await page.click('[data-action=options]:visible')
    await page.getByRole('button',{name:'Audio & timing'}).click()
  }
  const prefs=()=>page.evaluate(()=>JSON.parse(localStorage.options))
  await load()
  await page.getByText('Optimise',{exact:true}).click()
  await page.waitForSelector('.optimiser .fine:visible')
  const s=await prefs()
  console.log('Auto',s.tuned,s.globalOffset,s.visualOffset,s.hits)
  assert.ok(s.tuned.hz>20&&s.tuned.hz<600)
  assert.equal(s.globalOffset,0)
  assert.ok(s.visualOffset<=Math.round(1000/s.tuned.hz))
  if(s.tuned.outputMs>76)assert.equal(s.hits,false)
  if(process.env.SHOTS)await page.screenshot({path:process.env.SHOTS+'/optimise.png'})
  await page.getByText('Tap calibration',{exact:true}).click()
  await page.waitForFunction(()=>window.taps)
  await page.evaluate(async()=>{
    for(let i=2;i<12;i++){
      const target=cues*1000+i*500+30
      let left=Infinity
      do{
        const {performanceTime,contextTime}=taps.getOutputTimestamp()
        left=target-(contextTime*1000+performance.now()-performanceTime)
        if(left>0)await new Promise(r=>setTimeout(r,Math.max(1,left-3)))
      }while(left>0)
      window.dispatchEvent(new KeyboardEvent('keydown',{code:'Space',bubbles:true}))
    }
  })
  await page.waitForFunction(()=>JSON.parse(localStorage.options).tuned.hitCorrection!==0)
  const tuned=await prefs()
  console.log('Tap',tuned.globalOffset,tuned.visualOffset)
  assert.ok(Math.abs(tuned.globalOffset+30)<9)
  assert.equal(tuned.visualOffset+tuned.globalOffset,s.tuned.leadMs)
  await page.getByText('Undo',{exact:true}).click()
  assert.equal((await prefs()).globalOffset,0)
  await load()
  assert.equal((await prefs()).visualOffset,s.visualOffset)
  assert.deepEqual(errors,[])
  console.log('PASS')
}finally{await browser.close()}
