// Real Quaver packs plus a generated texture fixture. No desktop profile access.
import {chromium} from 'playwright-core'
import {zipSync} from 'fflate'
import {strict as assert} from 'node:assert'
import {resolve} from 'node:path'
const url=process.env.URL??'http://127.0.0.1:4189/'
const executablePath=process.env.CHROME
const browser=await chromium.launch({executablePath,headless:true,args:['--enable-gpu','--mute-audio']})
const page=await browser.newPage({viewport:{width:1440,height:840}})
page.setDefaultTimeout(15000)
const errors=[]
page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)})
const req=[]
page.on('request',r=>req.push([r.method(),r.url()]))
const wait=async n=>page.waitForTimeout(n)
const act=async n=>page.locator('[data-action='+n+']:visible').last().click()
const ready=()=>page.waitForSelector('#play:enabled')
const press=async code=>page.keyboard.press(code)
const ui=async id=>page.locator('#'+id).innerText()
try{
  await page.goto(url)
  await ready()
  const initial=await page.locator('.track').count()
  await page.setInputFiles('#pick',resolve(process.argv[2]))
  await page.waitForFunction(n=>document.querySelectorAll('.track').length===n,initial+1)
  const importedTitle=await ui('songTitle')
  await ready()
  assert.equal(await page.locator('.track').count(),initial+1)
  assert.equal(await page.locator('.level').count(),3)
  await page.reload()
  await ready()
  assert.equal(await ui('songTitle'),importedTitle)
  console.log('Uploaded real mapset',await ui('songTitle'),await ui('levels'))
  await page.setInputFiles('#pick',resolve(process.argv[3]))
  await page.waitForFunction(()=>document.querySelector('#toast').innerText==='Already in your library')
  await ready()
  assert.equal(await page.locator('.track').count(),initial+1)
  console.log('Current collection recognized')
  // Use fresh local graphics with the same paths and kinds as the file picker accepts.
  const image=await page.evaluate(()=>{
    const c=document.createElement('canvas');c.width=128;c.height=50
    const ctx=c.getContext('2d');ctx.fillStyle='#ff3030';ctx.fillRect(0,0,128,50)
    return c.toDataURL().split(',')[1]
  })
  const red=Buffer.from(image,'base64')
  const root='sample/Quaver.Resources/Quaver.Resources/Textures/Skins/'
  const entries={}
  for(const type of ['note-hitobject','note-holdbody','note-holdend','receptor-down','receptor-up'])for(let n=1;n<=4;n++)
    entries[root+'Bar/Keys4/'+(type.startsWith('note')?'HitObjects/':'Receptors/')+type+'-'+n+'.png']=red
  for(const kind of ['score','combo','song-time'])for(let n=0;n<10;n++)entries[root+'Shared/Numbers/'+kind+'-'+n+'.png']=red
  for(const kind of ['score-decimal','score-percent','song-time-colon','song-time-minus'])entries[root+'Shared/Numbers/'+kind+'.png']=red
  entries[root+'Shared/Judgements/judge-marv.png']=red
  await page.setInputFiles('#skinPick',{name:'Quaver-develop.zip',buffer:Buffer.from(zipSync(entries)),mimeType:'application/zip'})
  await page.waitForSelector('body.imported')
  await page.waitForSelector('#busy',{state:'hidden'})
  await page.reload()
  await page.waitForSelector('body.imported')
  await page.waitForSelector('#busy',{state:'hidden'})
  await ready()
  await act('preview')
  await page.waitForSelector('#game:visible')
  await page.waitForFunction(()=>Number(document.getElementById('points').textContent)>0)
  await wait(100)
  assert.ok(Number(await page.locator('#points').textContent())>0)
  assert.equal(await page.locator('#points canvas').count(),1)
  await press('Escape')
  await act('skin')
  await page.getByLabel('Use imported skin').uncheck()
  await act('close')
  assert.equal(await page.locator('body.imported').count(),0)
  console.log('Imported skin decoded, restored and rendered')
  await act('play')
  await page.waitForSelector('#game:visible')
  await page.waitForSelector('#results:visible',{timeout:26000})
  assert.equal(await ui('resultGrade'),'F')
  await press('Escape')
  await ready()
  assert.match(await ui('scores'),/F/)
  assert.equal(req.some(([m])=>m!=='GET'),false)
  assert.deepEqual(errors,[])
  console.log('PASS',browser.version(),url)
}finally{await browser.close()}
