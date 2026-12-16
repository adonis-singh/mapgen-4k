// Compare the actual travel of unmodified 4K notes with the display clock.
import { chromium } from 'playwright-core'
import { strict as assert } from 'node:assert'
const browser = await chromium.launch({
  executablePath: process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: true,
  args: ['--enable-gpu', '--mute-audio'],
})
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 840 }, deviceScaleFactor: 2 })
  await page.addInitScript(() => {
    const next = requestAnimationFrame.bind(window)
    const fill = CanvasRenderingContext2D.prototype.fillRect
    let stamp, current
    const frames = []
    window.requestAnimationFrame = (fn) =>
      next((t) => {
        stamp = t
        fn(t)
      })
    CanvasRenderingContext2D.prototype.fillRect = function (x, y, w, h) {
      if (this.canvas.id === 'field' && Math.abs(w - 82.6) < 0.01 && Math.abs(h - 31.203125) < 0.01) {
        if (!current || current.stamp !== stamp) {
          current = { stamp, now: performance.now(), notes: [] }
          frames.push(current)
        }
        current.notes.push([x, y])
      }
      fill.call(this, x, y, w, h)
    }
    window.readTravel = () => {
      const values = [],
        arrival = []
      for (let i = 1; i < frames.length; i++) {
        const a = frames[i - 1],
          b = frames[i],
          delta = b.stamp - a.stamp
        if (delta > 25 || delta < 1 || i < 40) continue
        const differences = []
        for (const [x, y] of a.notes) {
          const next = b.notes.find(([u, v]) => x === u && Math.abs(v - y - 1.275 * delta) < 50 && v !== y)
          if (next) differences.push((next[1] - y) / 1.275 - delta)
        }
        if (!differences.length) continue
        differences.sort((u, v) => u - v)
        values.push(differences[Math.floor(differences.length / 2)])
        arrival.push(b.now - a.now - delta)
      }
      function stats(samples) {
        const sorted = samples.map(Math.abs).sort((a, b) => a - b)
        const rank = (q) => +sorted[Math.floor(sorted.length * q)].toFixed(3)
        return {
          p50: rank(0.5),
          p95: rank(0.95),
          p99: rank(0.99),
          over2ms: sorted.filter((v) => v > 2).length,
        }
      }
      return { frames: values.length, travelMs: stats(values), callbackMs: stats(arrival) }
    }
  })
  const url = process.env.URL ?? 'http://127.0.0.1:4189/'
  await page.goto(url + '?map=chaoz-fantasy')
  await page.locator('#play:enabled').waitFor()
  await page.click('[data-action=preview]:visible')
  await page.waitForSelector('#game:visible')
  await page.waitForTimeout(30000)
  const data = await page.evaluate(() => window.readTravel())
  console.log(JSON.stringify(data))
  assert(data.frames > 400)
  assert(data.travelMs.p95 < 1, 'Note travel drift exceeded one millisecond at p95')
} finally {
  await browser.close()
}
