// Local browser regression exercise. Test music is silent and uses a temporary browser profile.
import {chromium} from 'playwright-core'
import {strict as assert} from 'node:assert'
import {zipSync,strToU8} from 'fflate'
import fs from 'node:fs/promises'
import path from 'node:path'
import {customize,observeSettings,verifySettings} from './settings.mjs'
const url=process.env.URL??'http://127.0.0.1:4189/'
const executablePath=process.env.CHROME
const out=process.env.SHOTS
const browser=await chromium.launch({executablePath,headless:true,args:['--enable-gpu','--mute-audio']})
const errors=[]
const page=await browser.newPage({viewport:{width:1440,height:840},deviceScaleFactor:1,reducedMotion:'no-preference'})
page.setDefaultTimeout(9000)
page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)})
page.on('console',m=>{if(m.type()==='error')console.log(m.text())})
const req=[]
page.on('request',r=>req.push([r.method(),r.url()]))
const wait=async n=>page.waitForTimeout(n)
const snap=async n=>{if(out){await fs.mkdir(out,{recursive:true});await page.screenshot({path:path.join(out,n+'.png')})}}
const act=async n=>page.locator('[data-action='+n+']:visible').last().click()
const ready=()=>page.waitForSelector('#play:enabled')
const press=async code=>page.keyboard.press(code)
const ui=async id=>page.locator('#'+id).innerText()
function fixture(){
  const sr=16000,pcm=Buffer.alloc(sr*2*4+44)
  pcm.write('RIFF');pcm.writeUInt32LE(pcm.length-8,4);pcm.write('WAVEfmt ',8);pcm.writeUInt32LE(16,16);pcm.writeUInt16LE(1,20);pcm.writeUInt16LE(1,22)
  pcm.writeUInt32LE(sr,24);pcm.writeUInt32LE(sr*2,28);pcm.writeUInt16LE(2,32);pcm.writeUInt16LE(16,34);pcm.write('data',36);pcm.writeUInt32LE(pcm.length-44,40)
  const chart={Title:'Timing exercise',Artist:'Test',Mode:'Keys4',Creator:'Browser test',AudioFile:'Silent.wav',DifficultyName:'Test',TimingPoints:[{StartTime:0,Bpm:120}],SliderVelocities:[{StartTime:650,Multiplier:1.2},{StartTime:1380,Multiplier:.75}],HitObjects:[
     {StartTime:500,Lane:1},{StartTime:500,Lane:3},{StartTime:1000,Lane:2,EndTime:1750},{StartTime:1400,Lane:4},{StartTime:2100,Lane:1}
  ]}
  return {name:'timing.qp',mimeType:'application/zip',buffer:Buffer.from(zipSync({'nested/chart.qua':strToU8(JSON.stringify(chart)),'nested/silent.wav':pcm}))}
}
try{
  await page.addInitScript(observeSettings)
  await page.addInitScript(()=>{
    const native=AudioBufferSourceNode.prototype.start
    AudioBufferSourceNode.prototype.start=function(when,offset,...args){
      if(this.buffer.duration<1)window.strikes.push([Math.round(this.buffer.duration*1000),this.playbackRate.value])
      if(this.buffer.duration>1){
        window.startTime=(when-offset)*1000
        window.soundContext=this.context
      }
      return native.call(this,when,offset,...args)
    }
  })
  await page.goto(url)
  await ready()
  await wait(350)
  const initial=await page.locator('.track').count()
  assert.equal(initial,6)
  assert.equal(await page.title(),'Mapgen · Rhythm Player')
  assert.equal(await page.locator('.brand').innerText(),'Mapgen')
  assert.match(await ui('songTitle'),/Mountain King/)
  await snap('library')
  await page.getByPlaceholder('Search for a map...').fill('chaoz')
  assert.equal(await page.locator('.track').count(),1)
  await ready()
  assert.match(await ui('songTitle'),/Chaoz Fantasy/)
  await press('Escape')
  await page.waitForFunction(count=>document.querySelectorAll('.track').length===count,initial)
  await page.locator('.track.selected').click()
  assert.equal(await page.locator('.track').count(),3)
  await press('ArrowRight')
  assert.equal(await page.locator('.level').last().getAttribute('aria-pressed'),'true')
  await press('ArrowLeft')
  await press('Escape')
  await ready()
  await act('options')
  await page.locator('.bindings button').first().click()
  await press('KeyD')
  assert.equal(await page.locator('.bindings button').first().innerText(),'D')
  await act('reset')
  await act('mods')
  await page.getByLabel('No Fail',{exact:true}).check()
  await act('close')
  await act('play')
  await page.waitForSelector('#game:visible')
  await wait(600)
  await snap('countdown')
  await press('Escape')
  await page.waitForSelector('#paused:visible')
  await act('options')
  await page.getByRole('button',{name:'HUD',exact:true}).click()
  await page.getByLabel('Judgment counters',{exact:true}).uncheck()
  await act('close')
  await page.waitForFunction(()=>document.querySelector('#judgements').hidden)
  await act('resume')
  await press('Backquote')
  await wait(350)
  await press('Escape')
  await press('KeyQ')
  await ready()
  await act('mods')
  await act('resetMods')
  await page.setInputFiles('#pick',fixture())
  await page.waitForFunction(()=>document.querySelector('#songTitle').innerText==='Timing exercise')
  await ready()
  await page.reload()
  await ready()
  assert.equal(await ui('songTitle'),'Timing exercise')
  assert.equal(await page.locator('.track').count(),initial+1)
  await act('options')
  await customize(page,snap)
  const before=req.length
  await act('play')
  await page.waitForSelector('#game:visible')
  // Play a chord, a hold with an overlapping tap, its release, and a final tap
  // on the actual device output timeline through DOM keyboard events.
  await page.evaluate(async()=>{
    const now=()=>{
      const ts=window.soundContext.getOutputTimestamp()
      return ts.contextTime*1000+performance.now()-ts.performanceTime-window.startTime
    }
    const play=[[500,'KeyA',1],[500,'KeyK',1],[595,'KeyA',0],[602,'KeyK',0],[1000,'KeyS',1],[1400,'KeyL',1],[1450,'KeyL',0],[1750,'KeyS',0],[2100,'KeyA',1],[2200,'KeyA',0]]
    for(const [time,code,down] of play){
      while(now()<time)await new Promise(r=>setTimeout(r,Math.min(15,Math.max(1,time-now()-3))))
      window.dispatchEvent(new KeyboardEvent(down?'keydown':'keyup',{code,bubbles:true}))
    }
  })
  await page.waitForSelector('#results:visible')
  console.log('Played',await ui('resultStats'),await ui('resultJudgements'),await ui('resultTiming'))
  assert.match(await ui('resultStats'),/6×/)
  assert.match(await ui('resultStats'),/1000000/)
  await verifySettings(page)
  assert.equal(req.slice(before).filter(([method,link])=>method!=='GET'||link.endsWith('.qp')).length,0)
  await snap('results')
  await press('Escape')
  assert.match(await ui('best'),/1000000/)
  await page.reload()
  await ready()
  assert.match(await ui('best'),/1000000/)
  await act('remove')
  await act('confirmRemove')
  await page.waitForFunction(n=>document.querySelectorAll('.track').length===n,initial)
  await ready()
  await page.setInputFiles('#pick',{name:'bad.qp',mimeType:'application/zip',buffer:Buffer.from('bad')})
  await page.waitForSelector('#toast:visible')
  await page.waitForSelector('#busy',{state:'hidden'})
  assert.equal(await page.locator('.track').count(),initial)
  await act('preview')
  await page.waitForSelector('#game:visible')
  await wait(6250)
  await snap('play')
  assert.ok(+await ui('points')>0)
  await press('Escape');await ready()
  await act('options')
  await page.getByRole('button',{name:'Hit sounds',exact:true}).click()
  page.once('dialog',dialog=>dialog.accept())
  await page.getByRole('button',{name:'Remove tone.wav'}).click()
  await page.waitForFunction(()=>JSON.parse(localStorage.options).voices.lanes[4][0]==='tap')
  await page.getByRole('button',{name:'Reset section'}).click()
  const saved=await page.evaluate(()=>JSON.parse(localStorage.options))
  assert.equal(saved.voices.pitch,0)
  assert.equal(saved.judgments.labels[0],'Spot on')
  await act('close')
  await page.reload();await ready()
  await page.setViewportSize({width:390,height:844})
  await wait(200)
  await snap('phone')
  assert.equal(await page.evaluate(()=>document.body.scrollWidth),390)
  for(const [old,slug,title] of [
    ['chaoz-fantasy-groove','chaoz-fantasy','Chaoz Fantasy'],
    ['glorious-morning-layers','glorious-morning','Glorious Morning'],
    ['the-entertainer-v7-grpo','the-entertainer','The Entertainer'],
  ]){
    await page.goto(new URL('?map='+old,url).href)
    await ready()
    assert.equal(await ui('songTitle'),title)
    assert.equal(new URL(page.url()).searchParams.get('map'),slug)
    assert.equal(await page.locator('.track').count(),initial)
  }
  assert.deepEqual(errors,[])
  assert.equal(req.some(([m])=>m!=='GET'),false)
  console.log('PASS',browser.version(),url)
}finally{await browser.close()}
