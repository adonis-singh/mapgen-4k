// SPDX-License-Identifier: MPL-2.0
import assert from 'node:assert/strict'
import {chromium} from 'playwright-core'
import fs from 'node:fs/promises'
import path from 'node:path'

const browser=await chromium.launch({executablePath:process.env.CHROME,args:['--mute-audio']})
try{
  const page=await browser.newPage({viewport:{width:1440,height:840},reducedMotion:'reduce'})
  const errors=[]
  page.setDefaultTimeout(16000)
  page.on('pageerror',err=>errors.push(err.message))
  const snap=async name=>{
    if(!process.env.SHOTS)return
    await fs.mkdir(process.env.SHOTS,{recursive:true})
    await page.screenshot({path:path.join(process.env.SHOTS,name+'.png')})
  }
  const action=name=>page.locator('[data-action='+name+']:visible').last().click()
  const button=name=>page.getByRole('button',{name,exact:true}).click()
  const placement=page.getByLabel('Right of lanes',{exact:true})
  const side=page.locator('.sample-stage .side-feedback')
  const ready=()=>page.locator('#play:enabled').waitFor()
  const checkSide=async stage=>{
    const area=page.locator(stage+' .side-feedback')
    const bounds=await area.boundingBox()
    const field=await page.locator(stage+' canvas:first-child').boundingBox()
    assert.ok(bounds.x>=field.x+field.width-1)
    assert.ok(bounds.x+bounds.width<=page.viewportSize().width+1)
    return area.evaluate(canvas=>{
      const {width:w,height:h}=canvas
      const pixels=canvas.getContext('2d').getImageData(0,0,w,h).data
      let combo=0,grade=0
      for(let y=0;y<h;y++)for(let x=0;x<w;x++){
        if(pixels[(y*w+x)*4+3]<80)continue
        if(y<h*.58)combo++
        else grade++
      }
      return [combo>0,grade>0]
    })
  }
  await page.goto(process.env.URL??'http://127.0.0.1:4189/')
  await ready()
  await action('options')
  await button('HUD')
  assert.equal(await placement.inputValue(),'none')
  await placement.selectOption('both')
  assert.deepEqual(await checkSide('.sample-stage'),[true,true])
  await snap('settings')
  await placement.selectOption('combo')
  assert.deepEqual(await checkSide('.sample-stage'),[true,false])
  await button('Judgments')
  await placement.selectOption('judgments')
  assert.deepEqual(await checkSide('.sample-stage'),[false,true])
  await placement.selectOption('both')
  await page.getByLabel('Preview judgment').selectOption({label:'Perfect'})
  const rect=await side.boundingBox()
  await page.mouse.move(rect.x+rect.width/2,rect.y+rect.height*.64)
  await page.mouse.down()
  await page.mouse.move(rect.x+rect.width*.6,rect.y+rect.height*.72,{steps:4})
  await page.mouse.up()
  assert.equal(await page.getByLabel('Vertical',{exact:true}).inputValue(),'72')
  assert.equal(await page.getByLabel('Horizontal',{exact:true}).inputValue(),'60')
  await snap('judgments')
  await button('Reset section')
  await button('HUD')
  await placement.selectOption('both')
  await page.setViewportSize({width:390,height:844})
  await snap('phone-settings')
  await button('Done')
  await page.setViewportSize({width:1440,height:840})
  await page.reload()
  await ready()
  assert.equal(await page.evaluate(()=>JSON.parse(localStorage.options).rightHud),'both')
  await action('preview')
  await page.waitForFunction(()=>Number(document.querySelector('#points').textContent)>20000)
  assert.deepEqual(await checkSide('#stage'),[true,true])
  await snap('game')
  assert.equal((await page.locator('#judgements').boundingBox()).x,0)
  for(const [width,height] of [[1024,768],[768,1024],[390,844],[1920,1080]]){
    await page.setViewportSize({width,height})
    await page.waitForTimeout(150)
    assert.equal((await checkSide('#stage'))[0],true)
    const totals=await page.locator('#judgements').boundingBox()
    if(totals)assert.ok(totals.x+totals.width<=(await page.locator('#field').boundingBox()).x)
    await snap('game-'+width)
  }
  await page.keyboard.press('Escape')
  await ready()
  await action('play')
  await page.locator('#game:visible').waitFor()
  await page.keyboard.press('Escape')
  await page.locator('#paused:visible').waitFor()
  await action('options')
  await button('HUD')
  await button('Reset section')
  assert.equal(await placement.inputValue(),'none')
  await button('Done')
  await page.locator('#stage .side-feedback').waitFor({state:'hidden'})
  await action('resume')
  await page.locator('#paused').waitFor({state:'hidden'})
  assert.deepEqual(errors,[])
  console.log('PASS',browser.version(),'preview, both and individual placements, drag, persistence, play, resize and reset')
}finally{await browser.close()}
