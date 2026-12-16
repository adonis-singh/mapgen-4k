// SPDX-License-Identifier: MPL-2.0
// Pass a generated .qp. Use the local Wrangler server for private recordings.
import assert from 'node:assert/strict'
import { readFile, mkdir } from 'node:fs/promises'
import { chromium } from 'playwright-core'

const { CHROME, SHOTS, URL: origin } = process.env
const file = process.argv[2]
await mkdir(SHOTS, { recursive: true })
const browser = await chromium.launch({ executablePath: CHROME, args: ['--mute-audio'] })
const errors = []
async function open(url, width = 1280) {
  const page = await browser.newPage({
    viewport: { width, height: 800 },
    permissions: ['clipboard-read', 'clipboard-write'],
  })
  page.setDefaultTimeout(15000)
  page.on('pageerror', (e) => errors.push(e.message))
  page.on('request', (req) => {
    if (req.url().includes('/api/jobs')) errors.push('Unexpected GPU request')
  })
  await page.goto(url)
  await page.locator('#play:enabled').waitFor()
  return page
}
const click = (p, name) => p.getByRole('button', { name, exact: true }).click()
const shot = (p, name) => p.screenshot({ path: SHOTS + '/' + name + '.png' })
async function wait(p, selector) {
  const el = p.locator(selector + ', .share-message:not(:empty)').first()
  await el.waitFor()
  assert(!(await el.evaluate((e) => e.classList.contains('share-message'))), await el.textContent())
}
try {
  const sender = await open(origin)
  assert(await sender.locator('#share').isHidden())
  const initial = await sender.locator('.track').count()
  await sender.locator('#pick').setInputFiles(file)
  await sender.locator('#share').waitFor()
  const levels = await sender.locator('.level').count()
  if (levels > 1) await sender.locator('.level:not(.selected)').last().click()
  const title = await sender.locator('#songTitle').innerText()
  const choice = await sender.locator('.level.selected').innerText()
  await shot(sender, 'selected')
  await click(sender, 'Share map')
  await shot(sender, 'create')
  await click(sender, 'Create link')
  await wait(sender, '.share-url')
  await click(sender, 'Copy link')
  await sender.getByRole('button', { name: 'Copied' }).waitFor()
  const link = await sender.evaluate(() => navigator.clipboard.readText())
  assert.equal(link, await sender.locator('.share-url').inputValue())
  await shot(sender, 'copy')
  await sender.reload()
  await click(sender, 'Share map')
  assert.equal(link, await sender.locator('.share-url').inputValue())
  const recipient = await open(link, 390)
  await wait(recipient, '#content .primary')
  assert.equal(await recipient.locator('.export-title').textContent(), title)
  assert.equal(await recipient.locator('.track').count(), initial)
  await shot(recipient, 'receive')
  await click(recipient, 'Add to library')
  await recipient.locator('#share:visible').waitFor()
  assert.equal(await recipient.locator('#songTitle').innerText(), title)
  assert.equal(await recipient.locator('.level.selected').innerText(), choice)
  assert.equal(await recipient.locator('.level').count(), levels)
  assert.equal(await recipient.locator('.track').count(), initial + 1)
  await shot(recipient, 'import')
  await recipient.setViewportSize({ width: 1280, height: 800 })
  await click(recipient, 'Share map')
  assert.equal(await recipient.locator('.revoke').count(), 0)
  await recipient.keyboard.press('Escape')
  const download = recipient.waitForEvent('download')
  await recipient.locator('#download').click()
  await recipient.locator('[data-format=qp]').click()
  assert.deepEqual(await readFile(await (await download).path()), await readFile(file))
  await recipient.goto(link)
  await click(recipient, 'Add to library')
  await recipient.locator('#panel').waitFor({ state: 'hidden' })
  assert.equal(await recipient.locator('.track').count(), initial + 1)
  await click(sender, 'Revoke link')
  await sender.getByText('Link revoked.', { exact: false }).waitFor()
  const expired = await open(link)
  await expired.getByText('This link has expired or been revoked.').waitFor()
  await shot(expired, 'revoked')
  await recipient.reload()
  await recipient.locator('#share').waitFor()
  await recipient.locator('[data-action="preview"]:visible').click()
  await recipient.waitForFunction(() => Number(document.querySelector('#points').textContent) > 0, null, {
    timeout: 30000,
  })
  await shot(recipient, 'playing')
  assert.deepEqual(errors, [])
  console.log(
    'PASS',
    levels,
    'difficulties, separate browsers, identical .qp, deduplication, revocation and saved playback',
  )
} finally {
  await browser.close()
}
