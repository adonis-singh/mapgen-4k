// Real browser run against the private generation service. Supply a local song or a public video.
import { chromium } from 'playwright-core'
import { strict as assert } from 'node:assert'
import fs from 'node:fs/promises'
import path from 'node:path'
import { unzipSync } from 'fflate'

const [input, target = 'auto'] = process.argv.slice(2)
const mode = ['auto','easy','hard'].includes(target) ? target : 'custom'
const levels = mode === 'custom' ? target.trim().split(/\s*,\s*|\s+/).map(Number) : []
assert(input && process.env.URL && process.env.SHOTS)
const youtube = /^https:\/\//.test(input)
const output = process.env.SHOTS
await fs.mkdir(output, { recursive: true })
const browser = await chromium.launch({
  executablePath: process.env.CHROME,
  headless: true,
  args: ['--enable-gpu', '--mute-audio'],
})
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 840 }, deviceScaleFactor: 2 })
  const errors = []
  page.setDefaultTimeout(20000)
  page.on('pageerror', (e) => errors.push(e.message))
  const snap = (name) => page.screenshot({ path: path.join(output, name + '.png') })
  const started = Date.now()
  let submitted = 0,
    deleted = 0
  page.on('response', (res) => {
    const route = new URL(res.url()).pathname
    if (!route.startsWith('/api/jobs') || !res.ok()) return
    if (res.request().method() === 'DELETE') {
      deleted++
      return
    }
    if (res.request().method() === 'POST') submitted++
  })
  await page.exposeFunction('stage', (text) => console.log(Math.round((Date.now() - started) / 1000), text))
  await page.addInitScript(() =>
    window.addEventListener('DOMContentLoaded', () => {
      let previous = ''
      const stage = document.querySelector('#makingStage')
      new MutationObserver(() => {
        if (stage.textContent !== previous) {
          previous = stage.textContent
          if (previous) window.stage(previous)
        }
      }).observe(stage, { childList: true })
    }),
  )
  await page.goto(process.env.URL)
  await page.locator('#play:enabled,#home:visible').first().waitFor()
  const initial = await page.locator('.track').count()
  const create = page.locator('[data-action="create"]:visible')
  await create.click()
  assert.ok(await page.getByRole('radio',{name:'Auto'}).isChecked())
  assert.ok(await page.locator('#targetQ').isDisabled())
  await snap('upload')
  if (youtube) {
    await page.locator('#linkTab').click()
    await page.locator('#videoUrl').fill(input)
    await snap('youtube')
  } else await page.locator('#songFile').setInputFiles(input)
  if(mode !== 'auto')await page.locator('input[name=difficulty][value='+mode+']').check()
  if(mode === 'custom')await page.locator('#targetQ').fill(target)
  await snap('selected')
  await page.locator('#makeNow').click()
  await page.waitForFunction(
    () => localStorage.getItem('mapgen.job') || !document.querySelector('#makerError').hidden,
  )
  assert.equal(
    await page.locator('#makerError').isVisible(),
    false,
    await page.locator('#makerError').textContent(),
  )
  await page.locator('#continuePlaying').click()
  await page.reload()
  await page.locator('#play:enabled,#home:visible').first().waitFor()
  await create.click()
  await page.locator('#making').waitFor()
  await snap('generating')
  await page.waitForFunction(
    () =>
      !document.querySelector('#makerError').hidden ||
      (!document.querySelector('#maker').open && !localStorage.getItem('mapgen.job')),
    null,
    { timeout: 1800000 },
  )
  assert.equal(
    await page.locator('#makerError').isVisible(),
    false,
    await page.locator('#makerError').textContent(),
  )
  await page.locator('#download:visible').waitFor()
  assert.equal(submitted, 1)
  assert.equal(await page.locator('.track').count(), initial + 1)
  assert.equal(await page.locator('.level').count(), levels.length || 1)
  if(mode === 'custom')assert.equal(await page.locator('#targetQ').inputValue(), levels.join(', '))
  const title = await page.locator('#songTitle').innerText()
  const selected = await page.locator('.level.selected').innerText()
  await page.waitForTimeout(500)
  await snap('ready')
  const download = page.waitForEvent('download')
  await page.locator('#download').click()
  await page.locator('[data-format=qp]').click()
  const file = await download
  assert.match(file.suggestedFilename(), /\.qp$/i)
  const pack = path.join(output, 'result.qp')
  await file.saveAs(pack)
  const archive = unzipSync(await fs.readFile(pack))
  const charts = Object.keys(archive).filter((f) => f.endsWith('.qua'))
  if(mode === 'custom')assert.deepEqual(charts.map(name => Number(name.match(/\(([\d.]+)\)\]\.qua$/)[1])), levels)
  else {
    assert.equal(charts.length,1)
    assert.ok(charts[0].toLowerCase().endsWith('['+mode+'].qua'))
  }
  assert(archive['audio.mp3'].length > 1000)
  assert.equal(deleted, 1)
  await page.reload()
  await page.locator('#download:visible').waitFor()
  assert.equal(await page.locator('#songTitle').innerText(), title)
  await page.locator('[data-action="preview"]:visible').click()
  await page.locator('#game:visible').waitFor()
  await page.waitForFunction(() => Number(document.querySelector('#points').textContent) > 0, null, {
    timeout: 30000,
  })
  const points = () => page.locator('#points').textContent().then(Number)
  const first = await points()
  await page.waitForTimeout(4000)
  const second = await points()
  await snap('playing')
  assert(second > first)
  await page.keyboard.press('Escape')
  await page.locator('#library:visible').waitFor()
  assert.deepEqual(errors, [])
  console.log('PASS', title, selected, first, second, 'elapsed', Math.round((Date.now() - started) / 1000))
} finally {
  await browser.close()
}
