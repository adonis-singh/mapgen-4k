// SPDX-License-Identifier: MPL-2.0
// Load the static distribution under a project subpath with no backend.
import {chromium} from 'playwright-core'
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import path from 'node:path'
import {createServer} from 'node:http'
import {once} from 'node:events'
import {createHash} from 'node:crypto'
import {readPack} from '../src/pack.ts'
import {Play} from '../src/score.ts'
import {unzipSync} from 'fflate'

const site=path.resolve('dist-demo')
const source=unzipSync(await fs.readFile(path.join(site,'source.zip')))
assert.deepEqual(Buffer.from(source.NOTICE),await fs.readFile('NOTICE'))
assert.ok((await fs.readFile(path.join(site,'licenses.txt'),'utf8')).includes('Swan & The Quaver Team'))
assert.ok(!(await fs.readFile(path.join(site,'player.js'),'utf8')).includes('api/jobs'))

const catalog=JSON.parse(await fs.readFile(path.join(site,'catalog.json')))
assert.deepEqual(catalog.map(s=>s.title),['In the Hall of the Mountain King','At the Speed of Light','Chaoz Fantasy','Glorious Morning','The Entertainer','Monkeys Spinning Monkeys'])
for(const song of catalog){
  const raw=await fs.readFile(path.join(site,song.url))
  const pack=await readPack(Uint8Array.from(raw).buffer)
  assert.equal(song.id,pack.song.id)
  assert.equal(pack.charts.length,3)
  for(const [i,chart] of pack.charts.entries()){
    assert.equal(chart.creator,'mapgen')
    assert.equal(chart.rating,song.levels[i].rating)
    const game=new Play(chart,1,false,true,()=>{})
    game.tick(chart.duration+500)
    assert.equal(game.score.total,chart.count+chart.holds)
    assert.equal(game.score.score,1000000)
  }
}
const browser=await chromium.launch({executablePath:process.env.CHROME,args:['--mute-audio']})
const errors=[]
const types={'.html':'text/html','.js':'text/javascript','.css':'text/css','.json':'application/json','.svg':'image/svg+xml','.woff2':'font/woff2'}
const files=new Set(await fs.readdir(site,{recursive:true}))
const server=createServer(async(req,res)=>{
  const url=new URL(req.url,'http://127.0.0.1')
  const file=url.pathname.slice('/mapgen/'.length)||'index.html'
  if(req.method!=='GET'||!url.pathname.startsWith('/mapgen/')||!files.has(file)){
    errors.push(req.method+' '+req.url)
    res.writeHead(404).end()
    return
  }
  res.setHeader('Content-Type',types[path.extname(file)]??'application/octet-stream')
  res.end(await fs.readFile(path.join(site,file)))
})
try{
  server.listen(0,'127.0.0.1')
  await once(server,'listening')
  const base='http://127.0.0.1:'+server.address().port+'/mapgen/'
  const page=await browser.newPage({viewport:{width:1440,height:840}})
  page.setDefaultTimeout(13000)
  page.on('pageerror',e=>errors.push(e.message))
  page.on('request',req=>{
    if(req.url().startsWith('http')&&!req.url().startsWith(base))errors.push(req.url())
  })
  const ready=()=>page.locator('#play:enabled').waitFor()
  const capture=async name=>{
    if(!process.env.SHOTS)return
    await fs.mkdir(process.env.SHOTS,{recursive:true})
    await page.screenshot({path:path.join(process.env.SHOTS,name+'.png')})
  }
  for(const [i,song] of catalog.entries()){
    console.log('Playing',song.title)
    await page.goto(base+'?map='+song.slug)
    await ready()
    assert.equal(await page.locator('#maker,[data-action=create]').count(),0)
    assert.equal(await page.locator('.track').count(),catalog.length)
    assert.equal(await page.locator('#songTitle').innerText(),song.title)
    const level=page.locator('.level').nth(i%3)
    if(await level.getAttribute('aria-pressed')!=='true')await level.click()
    await ready()
    await page.waitForTimeout(330)
    if(i===0)await capture('library')
    const download=page.waitForEvent('download',{timeout:20000})
    await page.locator('#download').click()
    await page.locator('[data-format=qp]').click()
    const saved=await download
    const sha=createHash('sha256').update(await fs.readFile(await saved.path())).digest('hex')
    assert.equal(sha,song.id)
    await saved.delete()
    await page.locator('[data-action=preview]:visible').click()
    await page.waitForFunction(()=>Number(document.querySelector('#points').textContent)>0)
    await page.waitForTimeout(650)
    await capture(song.slug)
    await page.keyboard.press('Escape')
    await ready()
  }
  await page.locator('.brand[data-action=home]:visible').click()
  await page.locator('[data-action=about]:visible').click()
  assert.equal(await page.locator('a[href="source.zip"]').count(),1)
  assert.equal(await page.locator('a[href="demo.txt"]').count(),1)
  await page.keyboard.press('Escape')
  await page.locator('#openLibrary').click()
  await page.setViewportSize({width:390,height:844})
  await capture('mobile')
  assert.equal(await page.evaluate(()=>document.body.scrollWidth),390)
  assert.deepEqual(errors,[])
  console.log('PASS · 18 charts, 6 downloads, playback, local assets, credits and mobile layout')
}finally{server.close();await browser.close()}
