// SPDX-License-Identifier: MPL-2.0
// Browser test against the player. A song argument runs one GPU job on the upload build.
import {chromium} from 'playwright-core'
import fs from 'node:fs/promises'
import path from 'node:path'
import assert from 'node:assert/strict'
import {unzipSync} from 'fflate'
const browser=await chromium.launch({executablePath:process.env.CHROME,args:['--mute-audio']})
try{
  const page=await browser.newPage({viewport:{width:1440,height:840}})
  page.setDefaultTimeout(20000)
  const errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  const out=process.env.SHOTS
  await fs.mkdir(out,{recursive:true})
  const snap=id=>page.screenshot({path:path.join(out,id+'.png')})
  const count=()=>page.locator('.track').count()
  const ready=()=>page.locator('#play:enabled').waitFor()
  const upload=async(inputs,n)=>{
    await page.setInputFiles('#pick',inputs)
    await page.waitForFunction(n=>document.querySelectorAll('.track').length===n,n)
    await ready()
  }
  const exportSong=async format=>{
    await page.locator('#download').click()
    if(format==='osz')await snap('export')
    const [download]=await Promise.all([page.waitForEvent('download'),page.locator('[data-format='+format+']').click()])
    const file=path.join(out,download.suggestedFilename())
    await download.saveAs(file)
    await download.delete()
    return file
  }
  const song=process.argv[2]
  await page.goto(process.env.URL+(song?'':'?map=in-the-hall-of-the-mountain-king'))
  if(song){
    await page.locator('#home:visible').waitFor()
    await page.locator('#home [data-action=create]').click()
    await page.locator('#songFile').setInputFiles(song)
    await page.getByRole('radio',{name:'Custom'}).check()
    await page.locator('#targetQ').fill('9.5, 14')
    await page.selectOption('#output','osz')
    await snap('output')
    await page.locator('#makeNow').click()
    await page.waitForFunction(()=>localStorage.getItem('mapgen.job'))
    await page.reload()
    const download=await page.waitForEvent('download',{timeout:240000})
    assert.match(download.suggestedFilename(),/\.osz$/)
    const file=path.join(out,download.suggestedFilename())
    await download.saveAs(file)
    await page.waitForFunction(()=>!localStorage.getItem('mapgen.job'))
    await page.reload()
    await page.locator('#home:visible').waitFor()
    assert.equal(await count(),0)
    await upload(file,1)
    assert.equal(await page.locator('.level').count(),2)
  }else{
    await ready()
    const initial=await count()
    assert.equal(await page.locator('#library header [data-action=music],.profile').count(),0)
    assert.equal(await page.locator('.leaderboard').isVisible(),false)
    await page.waitForTimeout(300)
    await snap('library')
    const osz=await exportSong('osz')
    assert.match(osz,/\.osz$/)
    const sm=await exportSong('sm')
    assert.match(sm,/\.zip$/)
    await upload(osz,initial+1)
    await page.reload();await ready()
    await snap('imported')
    assert.equal(await page.locator('.level').count(),3)
    const native=await fs.readFile(osz)
    assert.deepEqual(await fs.readFile(await exportSong('osz')),native)
    const qp=await exportSong('qp')
    assert.equal(Object.keys(unzipSync(await fs.readFile(qp))).filter(s=>s.endsWith('.qua')).length,3)
    await upload(sm,initial+2)
    assert.equal(await page.locator('.level').count(),3)
    const files=unzipSync(await fs.readFile(sm))
    const loose=Object.entries(files).filter(([name])=>/\.(sm|mp3)$/i.test(name)).map(([file,data])=>({
      name:path.basename(file),buffer:Buffer.from(data),mimeType:'application/octet-stream'
    }))
    await upload(loose,initial+3)
    await page.reload();await ready()
    assert.equal(await page.locator('.level').count(),3)
    await page.setViewportSize({width:390,height:844})
    await page.locator('#download').click()
    await snap('mobile-export')
    await page.keyboard.press('Escape')
    await page.setViewportSize({width:1440,height:840})
  }
  await page.locator('[data-action=preview]:visible').click()
  await page.waitForFunction(()=>Number(document.querySelector('#points').textContent)>0)
  await snap('playing')
  assert.deepEqual(errors,[])
  console.log('PASS',browser.version(),song?'generated .osz directly without a library entry':'export, import and raw .sm with audio')
}finally{await browser.close()}
