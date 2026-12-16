// SPDX-License-Identifier: MPL-2.0
import { DurableObject } from 'cloudflare:workers'
export { SharedMaps } from './shares.mjs'
import { videoId } from './youtube.mjs'

const MiB = 1024 ** 2,
  minute = 60000
const error = (status, text) => new Response(text, { status })
const empty = () => new Response(null, { status: 204 })
const gone = () => error(404, 'This job has expired.')
const encoder = new TextEncoder()
const key = () => crypto.randomUUID() + crypto.randomUUID()
const methods = {
  '/api/share': ['HEAD', 'GET', 'POST', 'DELETE'],
  '/api/jobs': ['POST'],
  '/api/jobs/status': ['GET', 'DELETE'],
  '/api/jobs/map.qp': ['GET'],
  '/api/gpu/claim': ['POST'],
  '/api/gpu/progress': ['POST'],
  '/api/gpu/finish': ['POST'],
  '/api/gpu/error': ['POST'],
}

export default {
  async fetch(req, env) {
    const url = new URL(req.url)
    if (!methods[url.pathname]?.includes(req.method)) return gone()
    const sharing = url.pathname === '/api/share'
    if (!env.GPU_KEY) return error(503, 'Generation is offline.')
    const gpu = url.pathname.startsWith('/api/gpu/')
    if (gpu) {
      const token = encoder.encode(req.headers.get('Authorization') ?? '')
      const secret = encoder.encode('Bearer ' + env.GPU_KEY)
      if (token.length !== secret.length || !crypto.subtle.timingSafeEqual(token, secret)) return gone()
    } else if (req.method !== 'GET' && req.method !== 'HEAD') {
      if (req.headers.get('Origin') !== url.origin || req.headers.get('X-Mapgen') !== '1')
        return error(403, 'Use the Mapgen player.')
    }
    const headers = new Headers()
    for (const header of [
      'Content-Type',
      'Content-Length',
      'X-Mapgen-Title',
      'X-Mapgen-Job',
      'X-Mapgen-Share',
      'X-Mapgen-Revoke',
      'X-Lease',
      'X-Stage',
    ]) {
      if (req.headers.has(header)) headers.set(header, req.headers.get(header))
    }
    let video
    if (url.pathname === '/api/jobs' || (sharing && req.method === 'POST')) {
      const ip = req.headers.get('CF-Connecting-IP')
      if (!ip) return error(403, 'Missing client address.')
      const digest = await crypto.subtle.digest('SHA-256', encoder.encode(env.GPU_KEY + '|' + ip))
      const owner = Array.from(new Uint8Array(digest)).join('.')
      const limiter = sharing ? env.SHARE_UPLOAD : env.ADMISSION
      if (!(await limiter.limit({ key: owner })).success) return error(429, 'Try again in one minute.')
      headers.set('X-Owner', owner)
      if (!sharing && headers.get('Content-Type') === 'application/json') {
        const length = Number(headers.get('Content-Length'))
        if (!length || length > 4096) return error(400, 'Enter a single video link.')
        const link = await req.json().catch(() => null)
        video = videoId(link?.url)
        if (!video) return error(400, 'Paste a link to one YouTube or YouTube Music video.')
        headers.delete('Content-Length')
        headers.set('X-Mapgen-Title', 'YouTube')
        headers.set('X-Video', video)
      }
    }
    const queue = sharing ? env.SHARES.getByName('links') : env.QUEUE.getByName('mapgen')
    const result = await queue.fetch(
      video ? new Request(req.url, { method: 'POST', headers }) : new Request(req, { headers }),
    )
    const response = new Response(result.body, result)
    response.headers.set('Cache-Control', 'private, no-store')
    response.headers.set('X-Content-Type-Options', 'nosniff')
    return response
  },
}

// A single object serializes admissions and leases. Audio never passes through
// the private player. Reserve queue capacity before awaiting the request body.
export class MapQueue extends DurableObject {
  lastSeen = 0
  constructor(ctx, env) {
    super(ctx, env)
    this.sql = ctx.storage.sql
    this.run(
      'CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, owner TEXT, title TEXT, levels TEXT, state TEXT, stage TEXT, expiry INTEGER, lease TEXT)',
    )
    this.run(
      'CREATE TABLE IF NOT EXISTS chunks(job TEXT, part INTEGER, data BLOB, PRIMARY KEY(job,part), FOREIGN KEY(job) REFERENCES jobs(id) ON DELETE CASCADE)',
    )
    this.run('CREATE TABLE IF NOT EXISTS submissions(owner TEXT, time INTEGER)')
    this.run(
      'CREATE TABLE IF NOT EXISTS videos(job TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE, video TEXT)',
    )
  }
  run(query, ...args) {
    return this.sql.exec(query, ...args)
  }
  one(query, ...args) {
    return this.run(query, ...args).toArray()[0]
  }
  clean() {
    this.run('DELETE FROM jobs WHERE expiry<=?', Date.now())
    this.run('DELETE FROM submissions WHERE time<=?', Date.now() - 86400000)
  }
  async alarm() {
    this.clean()
    const { at } = this.one(
      'SELECT min(expiry) at FROM (SELECT expiry FROM jobs UNION ALL SELECT time+86400000 FROM submissions)',
    )
    if (at) await this.ctx.storage.setAlarm(at)
  }
  async schedule(at) {
    const next = await this.ctx.storage.getAlarm()
    if (!next || next > at) await this.ctx.storage.setAlarm(at)
  }
  write(id, buffer) {
    this.run('DELETE FROM chunks WHERE job=?', id)
    for (let i = 0; i < buffer.byteLength; i += MiB)
      this.run(
        'INSERT INTO chunks VALUES(?,?,?)',
        id,
        i,
        new Uint8Array(buffer, i, Math.min(MiB, buffer.byteLength - i)),
      )
  }
  read(id, headers) {
    const parts = this.run('SELECT data FROM chunks WHERE job=? ORDER BY part', id).toArray()
    return new Response(new Blob(parts.map((p) => p.data)), {
      headers: { 'Content-Type': 'application/octet-stream', ...headers },
    })
  }
  async submit(req, url) {
    if (Date.now() - this.lastSeen > 30000) return error(503, 'The GPU is offline. Try again later.')
    const video = req.headers.get('X-Video')
    const length = Number(req.headers.get('Content-Length'))
    if (!video) {
      if (req.headers.get('Content-Type') !== 'application/octet-stream')
        return error(415, 'Upload a song file.')
      if (!length || length > 12 * MiB) return error(413, 'Choose a file up to 12 MB.')
    }
    const token = url.searchParams.get('level') ?? 'auto'
    const levels = token.split(',').map(Number)
    if (!['auto', 'easy', 'hard'].includes(token) && (
      !/^(?:\d{1,2}(?:\.\d{0,3})?)(?:,\d{1,2}(?:\.\d{0,3})?){0,2}$/.test(token) ||
      levels.some((n) => n < 1 || n > 30) ||
      new Set(levels).size !== levels.length
    ))
      return error(400, 'Enter up to three distinct difficulties from 1 to 30, with up to 3 decimal places.')
    let title
    try {
      title = decodeURIComponent(req.headers.get('X-Mapgen-Title') ?? '')
        .replace(/[\x00-\x1f\x7f]/g, ' ')
        .trim()
        .slice(0, 120)
        .toWellFormed()
    } catch {
      return error(400, 'Invalid song title.')
    }
    if (!title) return error(400, 'Missing song title.')
    const owner = req.headers.get('X-Owner')
    const active = this.run(
      "SELECT owner,state FROM jobs WHERE state IN ('uploading','queued','running')",
    ).toArray()
    if (active.some((a) => a.owner === owner)) return error(429, 'Finish your current song first.')
    if (active.length >= 6 || active.filter((a) => a.state === 'uploading').length >= 2)
      return error(429, 'The queue is full. Try again in a minute.')
    if (
      this.one('SELECT count(*) n FROM submissions WHERE owner=? AND time>?', owner, Date.now() - 60 * minute)
        .n >= 3
    )
      return error(429, 'You can generate three songs per hour.')
    if (this.one('SELECT count(*) n FROM submissions').n >= 120)
      return error(429, 'The daily generation limit has been reached.')
    const id = key(),
      deadline = Date.now() + 2 * minute
    this.run('INSERT INTO submissions VALUES(?,?)', owner, Date.now())
    this.run(
      "INSERT INTO jobs VALUES(?,?,?,?,'uploading','Uploading',?,NULL)",
      id,
      owner,
      title,
      token,
      deadline,
    )
    await this.schedule(deadline)
    try {
      const data = video ? null : await req.arrayBuffer()
      if (Date.now() >= deadline || !this.one('SELECT id FROM jobs WHERE id=?', id)) return gone()
      if (data && data.byteLength !== length) throw new Error('incomplete')
      this.ctx.storage.transactionSync(() => {
        if (video) this.run('INSERT INTO videos VALUES(?,?)', id, video)
        else this.write(id, data)
        this.run(
          "UPDATE jobs SET state='queued',stage='Queued',expiry=? WHERE id=?",
          Date.now() + 15 * minute,
          id,
        )
      })
    } catch {
      this.run('DELETE FROM jobs WHERE id=?', id)
      return error(400, 'Upload failed. Try again.')
    }
    return Response.json({ id })
  }

  async fetch(req) {
    const url = new URL(req.url),
      path = url.pathname
    if (path === '/api/jobs') return this.submit(req, url)
    if (path.startsWith('/api/gpu/')) {
      this.lastSeen = Date.now()
      if (path === '/api/gpu/claim') {
        if (this.one("SELECT 1 FROM jobs WHERE state='running'")) return empty()
        const job = this.one(
          "SELECT * FROM jobs WHERE state='queued' AND expiry>? ORDER BY rowid LIMIT 1",
          Date.now(),
        )
        if (!job) return empty()
        const lease = key(),
          deadline = Date.now() + 4 * minute
        this.run(
          "UPDATE jobs SET state='running', stage='Preparing audio', lease=?, expiry=? WHERE id=?",
          lease,
          deadline,
          job.id,
        )
        const link = this.one('SELECT video FROM videos WHERE job=?', job.id)
        const headers = {
          'X-Lease': lease,
          'X-Levels': job.levels,
          'X-Title': encodeURIComponent(job.title),
        }
        const response = link
          ? new Response(null, { headers: { ...headers, 'X-Video': link.video } })
          : this.read(job.id, headers)
        this.run('DELETE FROM videos WHERE job=?', job.id)
        this.run('DELETE FROM chunks WHERE job=?', job.id)
        await this.schedule(deadline)
        return response
      }
      const lease = req.headers.get('X-Lease') ?? ''
      const job = this.one(
        "SELECT id FROM jobs WHERE lease=? AND state='running' AND expiry>?",
        lease,
        Date.now(),
      )
      if (!job) return gone()
      if (path === '/api/gpu/finish') {
        const length = Number(req.headers.get('Content-Length'))
        if (!length || length > 12 * MiB) return error(413, 'Pack too large.')
        const result = await req.arrayBuffer()
        if (!this.one("SELECT id FROM jobs WHERE lease=? AND state='running' AND expiry>?", lease, Date.now()))
          return gone()
        this.ctx.storage.transactionSync(() => {
          this.write(job.id, result)
          this.run(
            "UPDATE jobs SET state='ready',stage='Map ready',lease=NULL,expiry=? WHERE id=?",
            Date.now() + 15 * minute,
            job.id,
          )
        })
      } else {
        const message = decodeURIComponent(req.headers.get('X-Stage')).slice(0, 200)
        if (path === '/api/gpu/error')
          this.run("UPDATE jobs SET state='failed',stage=?,lease=NULL WHERE id=?", message, job.id)
        else this.run('UPDATE jobs SET stage=? WHERE id=? AND stage<>?', message, job.id, message)
      }
      return empty()
    }
    const id = req.headers.get('X-Mapgen-Job') ?? ''
    const job = this.one('SELECT rowid, title,stage,state FROM jobs WHERE id=? AND expiry>?', id, Date.now())
    if (!job) return gone()
    if (req.method === 'DELETE') {
      this.run('DELETE FROM jobs WHERE id=?', id)
      return empty()
    }
    if (path === '/api/jobs/map.qp') return job.state === 'ready' ? this.read(id, {}) : gone()
    const ahead =
      job.state === 'queued'
        ? this.one(
            "SELECT count(*) n FROM jobs WHERE state='running' OR (state='queued' AND rowid<?)",
            job.rowid,
          ).n
        : 0
    return Response.json({ state: job.state, stage: job.stage, title: job.title, ahead })
  }
}
