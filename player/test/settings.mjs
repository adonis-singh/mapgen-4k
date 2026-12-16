// SPDX-License-Identifier: MPL-2.0
import assert from 'node:assert/strict'

// Exercise the browser's real decoder and local sample storage with a short WAV.
function clip(ms){
  const sr=16000,pcm=Buffer.alloc(44+ms*sr/500)
  pcm.write('RIFF');pcm.writeUInt32LE(pcm.length-8,4);pcm.write('WAVEfmt ',8)
  pcm.writeUInt32LE(16,16);pcm.writeUInt16LE(1,20);pcm.writeUInt16LE(1,22)
  pcm.writeUInt32LE(sr,24);pcm.writeUInt32LE(sr*2,28);pcm.writeUInt16LE(2,32);pcm.writeUInt16LE(16,34)
  pcm.write('data',36);pcm.writeUInt32LE(pcm.length-44,40)
  for(let i=0;i<ms*sr/1000;i++)pcm.writeInt16LE(Math.round(6000*Math.sin(i*.25)),44+i*2)
  return {name:'tone.wav',mimeType:'audio/wav',buffer:pcm}
}

export async function customize(page,snap){
  const button=name=>page.getByRole('button',{name,exact:true})
  const tab=name=>button(name).click()
  const input=name=>page.getByLabel(name,{exact:true})
  const options=()=>page.evaluate(()=>JSON.parse(localStorage.options))
  const value=(name,v)=>input(name).evaluate((el,v)=>{
    el.value=v
    el.dispatchEvent(new Event('input',{bubbles:true}))
  },v)
  await tab('Note colors')
  await page.locator('.palette',{hasText:'Sunset'}).click()
  await input('Match holds to taps').uncheck()
  await value('Lane 1 tap color','#23feac')
  await value('Lane 2 hold color','#e23596')
  await input('Key mode').selectOption('7')
  assert.notEqual(await input('Lane 1 tap color').inputValue(),'#23feac')
  await input('Key mode').selectOption('4')
  assert.equal(await input('Lane 2 hold color').inputValue(),'#e23596')
  await snap('note-colors')
  await tab('Judgments')
  await input('Animation').selectOption('rise')
  await input('Text style').selectOption('bold')
  await value('Duration',620)
  await value('Size',125)
  await value('Marvelous color','#66ffd9')
  await input('Marvelous label').fill('Spot on')
  await input('Show Okay').uncheck()
  await tab('Marvelous')
  await tab('Pause preview')
  const rect=await page.locator('.sample-stage canvas:first-child').boundingBox()
  await page.mouse.move(rect.x+rect.width*.5,rect.y+rect.height*.64)
  await page.mouse.down()
  await page.mouse.move(rect.x+rect.width*.62,rect.y+rect.height*.74,{steps:5})
  await page.mouse.up()
  await page.waitForFunction(()=>JSON.parse(localStorage.options).judgments.x===62)
  assert.equal((await options()).judgments.y,74)
  await snap('judgments')
  await tab('Resume preview')
  await tab('HUD')
  await input('Judgment counters').uncheck()
  await tab('Hit sounds')
  await input('Tap').selectOption('wood')
  await input('Hold release').selectOption('bell')
  await value('Pitch',12)
  await value('Hit volume',72)
  const file=page.locator('.settings-body input[type=file]')
  await file.setInputFiles(clip(5200))
  await page.getByText('Choose a hit sound up to 5 seconds long.').waitFor()
  await file.setInputFiles(clip(125))
  await button('Remove tone.wav').waitFor()
  const sample=(await options()).voices.tap
  await input('Lane 1 · A').selectOption(sample)
  await input('Tap').selectOption('wood')
  await tab('Listen to lane 1 · a')
  assert.deepEqual(await page.evaluate(()=>window.strikes.at(-1)),[125,2])
  await snap('sounds')
  await tab('Done')
  await page.reload()
  await page.locator('#play:enabled').waitFor()
  const s=await options()
  assert.equal(s.voices.lanes[4][0],sample)
  assert.equal(s.judgments.labels[0],'Spot on')
  assert.equal(s.judgments.visible[4],false)
  assert.equal(s.judgments.motion,'rise')
  assert.equal(s.notes.palettes[4].tap[0],'#23feac')
  assert.equal(s.notes.palettes[4].hold[1],'#e23596')
  assert.equal(s.hud.totals,false)
}

export function observeSettings(){
  const proto=CanvasRenderingContext2D.prototype
  const text=proto.fillText,rect=proto.fillRect,draw=proto.drawImage
  window.strikes=[]
  window.painted=new Set()
  proto.fillText=function(label,...args){
    if(label==='Spot on'&&this.fillStyle==='#66ffd9')this.canvas.custom=true
    return text.call(this,label,...args)
  }
  proto.fillRect=function(...args){
    if(this.canvas.id==='field'&&args[3]>15)window.painted.add(this.fillStyle)
    return rect.apply(this,args)
  }
  proto.drawImage=function(image,...args){
    if(this.canvas.id==='field'&&image.custom&&args[2]>100)window.painted.add('custom feedback')
    return draw.call(this,image,...args)
  }
}

export async function verifySettings(page){
  const data=await page.evaluate(()=>({sounds:strikes,colors:Array.from(painted)}))
  assert.deepEqual(data.sounds,[[125,2],[80,2],[80,2],[80,2],[260,2],[125,2]])
  for(const name of ['#23feac','#e23596','custom feedback'])assert.ok(data.colors.includes(name),name)
  assert.equal(await page.locator('#judgements').evaluate(el=>el.hidden),true)
  console.log('Verified custom notes, judgments, lane, tap and release audio after reload')
}
