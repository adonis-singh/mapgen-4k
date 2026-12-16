// Real-time audio/render exercise in an isolated muted Chrome profile.
import {chromium} from 'playwright-core'
import {strict as assert} from 'node:assert'
const url=process.env.URL??'http://127.0.0.1:4189/'
const executablePath=process.env.CHROME??'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
const viewport={width:Number(process.env.WIDTH??1440),height:Number(process.env.HEIGHT??840)}
const browser=await chromium.launch({executablePath,headless:true,args:['--enable-gpu','--mute-audio']})
try{
 const page=await browser.newPage({viewport,deviceScaleFactor:2})
 page.on('console',m=>{if(m.type()==='error')console.log(m.text())})
 const errors=[]
 page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)})
 await page.addInitScript(()=>{
   const real=window.requestAnimationFrame.bind(window)
   let prev=null,previousStart=0
   window.timings=[]
   window.requestAnimationFrame=fn=>real(t=>{
     const render=document.body?.dataset.screen==='game'
     const start=performance.now()
     fn(t)
     if(render){
       if(t===prev)return
       if(prev!==null)window.timings.push([t-prev,performance.now()-start,start-previousStart])
       prev=t;previousStart=start
     }else prev=null
   })
   const Native=AudioContext
   window.AudioContext=class extends Native{
     constructor(opts){super(opts);window.audio=this}
   }
 })
 await page.goto(url)
 await page.locator('#play:enabled').waitFor()
 const sys=await page.evaluate(()=>{
   const gl=document.createElement('canvas').getContext('webgl')
   const info=gl?.getExtension('WEBGL_debug_renderer_info')
   return {title:songTitle.innerText,renderer:info&&gl.getParameter(info.UNMASKED_RENDERER_WEBGL),sampleRate:window.audio.sampleRate,baseLatency:window.audio.baseLatency,dpr:devicePixelRatio}
 })
 console.log('Chrome',browser.version(),viewport,sys)
 const titles=process.argv.slice(2)
 if(!titles.length)titles.push('Chaoz Fantasy','Glorious Morning')
 for (const title of titles){
   if(!(await page.locator('#songTitle').innerText()).includes(title)){
     await page.locator('.track',{hasText:title}).first().click()
     await page.locator('#play:enabled').waitFor()
   }
   await page.locator('[data-action=mods]').click()
   await page.getByLabel('Autoplay',{exact:true}).check()
   await page.getByText('Done',{exact:true}).click()
   await page.evaluate(()=>window.timings=[])
   const before=Date.now()
   await page.click('#play')
   await page.waitForSelector('#game:visible')
   console.log('started',title,'at',new Date().toISOString(),await page.evaluate(()=>({latency:window.audio.outputLatency,state:window.audio.state,field:[field.width,field.height]})))
   await page.waitForSelector('#results:visible',{timeout:360000})
   const data=await page.evaluate(()=>{
     // Keep the original steady-state comparison and expose startup/teardown
     // stalls separately. rAF timestamps and actual callback arrival can differ.
     const all=window.timings,f=all.slice(30,-3)
     const stats=i=>{
       const a=f.map(v=>v[i]).sort((a,b)=>a-b)
       const pct=p=>Math.round(a[Math.floor((a.length-1)*p)]*1000)/1000
       return {p50:pct(.50),p95:pct(.95),p99:pct(.99),max:pct(1)}
     }
     return {
       frames:f.length,fps:Math.round(1e4*f.length/f.reduce((s,v)=>s+v[0],0))/10,
       frameMs:stats(0),workMs:stats(1),arrivalMs:stats(2),
       over25:f.filter(v=>v[0]>25).length,over50:f.filter(v=>v[0]>50).length,
       fullRunOver25:all.filter(v=>v[0]>25).length,fullRunOver50:all.filter(v=>v[0]>50).length,
       workOver120HzBudget:f.filter(v=>v[1]>1000/120).length,
       stats:resultStats.innerText,judgments:resultJudgements.innerText
     }
   })
   console.log(JSON.stringify({title,elapsed:(Date.now()-before)/1000,...data}))
   assert.match(data.stats,/1000000/)
   assert.match(data.stats,/100\.00%/)
   await page.keyboard.press('Escape')
   await page.waitForSelector('#library:visible')
 }
 assert.deepEqual(errors,[])
} finally{await browser.close()}
