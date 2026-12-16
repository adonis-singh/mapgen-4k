// SPDX-License-Identifier: MPL-2.0
// Check the deployed navigation and thumbnail persistence without submitting a job.
import { chromium } from 'playwright-core'
import assert from 'node:assert/strict'
import { mkdir } from 'node:fs/promises'
const { CHROME, SHOTS, URL } = process.env
const privateSite = process.env.MAPGEN_PRIVATE === '1'
await mkdir(SHOTS, { recursive: true })
const browser = await chromium.launch({ executablePath: CHROME, args: ['--mute-audio'] })
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 840 } })
  const errors = []
  page.on('pageerror', (e) => errors.push(e.message))
  const snap = (name) => page.screenshot({ path: SHOTS + '/' + name + '.png' })
  const color = (id) => page.locator('#' + id).evaluate((el) => getComputedStyle(el).color)
  const ready = () => page.locator('#play:enabled').waitFor()
  await page.goto(URL)
  await ready()
  assert.equal(await page.locator('.track').count(), privateSite ? 17 : 6)
  assert.equal(await page.locator('#linkTab').count(), 1)
  const home = await color('homeButton'),
    normal = await color('makeButton')
  assert.notEqual(home, normal)
  await snap('home')
  await page.locator('#makeButton').click()
  assert.ok(await page.locator('#maker').isVisible())
  await page.mouse.move(0, 0)
  await page.waitForTimeout(300)
  assert.equal(await color('makeButton'), home)
  assert.equal(await color('homeButton'), normal)
  await snap('make')
  await page.locator('#linkTab').click()
  await page.locator('#videoUrl').waitFor()
  await snap('youtube')
  await page.keyboard.press('Escape')
  await page.locator('#search').fill('zzzzzzzzzzz')
  await page.locator('#homeButton').click()
  assert.equal(await page.locator('#search').inputValue(), '')
  await page.waitForFunction(
    (expected) => getComputedStyle(document.getElementById('homeButton')).color === expected,
    home,
  )
  assert.equal(await color('homeButton'), home)
  if (process.argv[2]) {
    await page.locator('#pick').setInputFiles(process.argv[2])
    await page.waitForSelector('#sleeve[src^="data:image"]')
    await ready()
    await page.reload()
    await ready()
    await page.locator('#sleeve').evaluate((el) => el.decode())
    assert.ok(
      await page
        .locator('.track')
        .first()
        .locator('.track-art')
        .evaluate((el) => el.style.backgroundImage.includes('data:image/')),
    )
    await snap('art')
  }
  await page.setViewportSize({ width: 390, height: 844 })
  await snap('mobile')
  assert.ok(await page.locator('#library header').evaluate((el) => el.scrollWidth <= el.clientWidth))
  assert.deepEqual(errors, [])
  console.log('PASS', privateSite ? 'private' : 'public', 'navigation, modal, library, mobile layout')
} finally {
  await browser.close()
}
