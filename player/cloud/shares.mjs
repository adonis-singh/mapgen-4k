// SPDX-License-Identifier: MPL-2.0
import { DurableObject } from 'cloudflare:workers'
import { unzipSync, strFromU8 } from 'fflate'

const MiB = 1024 ** 2
const week = 7 * 86400000
const error = (status, text) => new Response(text, { status })
const gone = () => error(404, 'This link has expired or been revoked.')

// Check the layout of Mapgen's generated packs before storing them. Keep the
// original bytes so a second import has the same song ID and scores.
function checkPack(bytes) {
  let levels = 0
  const names = new Set()
  const files = unzipSync(bytes, {
    filter({ name, size, originalSize, compression }) {
      if (names.has(name) || !originalSize || (!compression && size !== originalSize)) throw Error()
      names.add(name)
      if (name === 'audio.mp3' || name === 'cover.jpg') {
        if (originalSize > (name === 'audio.mp3' ? 12 : 2) * MiB) throw Error()
      } else if (!/^[^/\\\x00-\x1f]+\.qua$/.test(name) || originalSize > MiB || ++levels > 3) throw Error()
      return true
    },
  })
  const mp3 = files['audio.mp3']
  if (
    !levels ||
    !mp3 ||
    !(strFromU8(mp3.subarray(0, 3), true) === 'ID3' || (mp3[0] === 255 && (mp3[1] & 224) === 224))
  )
    throw Error()
  const cover = files['cover.jpg']
  if (cover && (cover[0] !== 255 || cover[1] !== 216)) throw Error()
  for (const name of names) {
    if (!name.endsWith('.qua')) continue
    const chart = strFromU8(files[name])
    if (
      !/^Creator: mapgen(?: v\d+)?$/im.test(chart) ||
      !/^AudioFile: audio\.mp3$/m.test(chart) ||
      !/^Mode: Keys4$/m.test(chart) ||
      !/^HitObjects:\n- /m.test(chart)
    )
      throw Error()
  }
  return levels
}

// Separate storage and admission from generation so a shared link never
// holds a GPU slot or retains the original upload or its job credentials.
export class SharedMaps extends DurableObject {
  uploading = 0
  constructor(ctx, env) {
    super(ctx, env)
    this.sql = ctx.storage.sql
    this.sql.exec(
      'CREATE TABLE IF NOT EXISTS links(id TEXT PRIMARY KEY, revoke TEXT, title TEXT, levels INTEGER, size INTEGER, expiry INTEGER)',
    )
    this.sql.exec(
      'CREATE TABLE IF NOT EXISTS parts(id TEXT REFERENCES links(id) ON DELETE CASCADE, n INTEGER, data BLOB, PRIMARY KEY(id,n))',
    )
    this.sql.exec('CREATE TABLE IF NOT EXISTS uploads(owner TEXT, time INTEGER)')
  }

  async alarm() {
    this.sql.exec('DELETE FROM links WHERE expiry<=?', Date.now())
    this.sql.exec('DELETE FROM uploads WHERE time<=?', Date.now() - 3600000)
    const { at } = this.sql
      .exec(
        'SELECT min(expiry) at FROM (SELECT expiry FROM links UNION ALL SELECT time+3600000 FROM uploads)',
      )
      .one()
    if (at) await this.ctx.storage.setAlarm(at)
  }

  async publish(req) {
    const size = Number(req.headers.get('Content-Length'))
    if (!(size > 0 && size <= 12 * MiB)) return error(413, 'Share a map up to 12 MB.')
    const owner = req.headers.get('X-Owner')
    const title = req.headers.get('X-Mapgen-Title')
    if (!title || title.length > 2000 || req.headers.get('Content-Type') !== 'application/octet-stream')
      return error(400, 'Choose a generated map.')
    try {
      decodeURIComponent(title)
    } catch {
      return error(400, 'Invalid song title.')
    }
    if (
      this.sql
        .exec('SELECT count(*) n FROM uploads WHERE owner=? AND time>?', owner, Date.now() - 3600000)
        .one().n >= 10
    )
      return error(429, 'You can create ten links per hour.')
    this.sql.exec('INSERT INTO uploads VALUES(?,?)', owner, Date.now())
    const at = Date.now() + 3600000
    const next = await this.ctx.storage.getAlarm()
    if (!next || next > at) await this.ctx.storage.setAlarm(at)
    const bytes = new Uint8Array(await req.arrayBuffer())
    let levels
    try {
      if (bytes.length !== size) throw Error()
      levels = checkPack(bytes)
    } catch {
      return error(400, 'Choose a 4-key Mapgen pack with up to three difficulties.')
    }
    const id = crypto.randomUUID(),
      revoke = crypto.randomUUID(),
      expiry = Date.now() + week
    const { used } = this.sql.exec('SELECT coalesce(sum(size),0) used FROM links').one()
    if (used + size > 768 * MiB) return error(503, 'Shared map storage is full. Try again later.')
    this.ctx.storage.transactionSync(() => {
      this.sql.exec('INSERT INTO links VALUES(?,?,?,?,?,?)', id, revoke, title, levels, size, expiry)
      for (let i = 0; i < size; i += MiB)
        this.sql.exec('INSERT INTO parts VALUES(?,?,?)', id, i, bytes.subarray(i, i + MiB))
    })
    return Response.json({ id, revoke, expiry })
  }

  async fetch(req) {
    if (req.method === 'POST') {
      if (this.uploading >= 2) return error(429, 'Two maps are uploading. Try again shortly.')
      this.uploading++
      try {
        return await this.publish(req)
      } finally {
        this.uploading--
      }
    }
    const id = req.headers.get('X-Mapgen-Share') ?? ''
    if (req.method === 'DELETE') {
      const result = this.sql.exec(
        'DELETE FROM links WHERE id=? AND revoke=? RETURNING id',
        id,
        req.headers.get('X-Mapgen-Revoke') ?? '',
      )
      return result.toArray().length ? new Response(null, { status: 204 }) : gone()
    }
    const [link] = this.sql
      .exec('SELECT title,levels,size FROM links WHERE id=? AND expiry>?', id, Date.now())
      .toArray()
    if (!link) return gone()
    const headers = {
      'X-Mapgen-Title': link.title,
      'X-Mapgen-Levels': String(link.levels),
      'X-Mapgen-Size': String(link.size),
      'Content-Type': 'application/octet-stream',
      'Content-Disposition': 'attachment; filename="map.qp"',
    }
    if (req.method === 'HEAD') return new Response(null, { headers })
    const parts = this.sql.exec('SELECT data FROM parts WHERE id=? ORDER BY n', id).toArray()
    return new Response(new Blob(parts.map((p) => p.data)), { headers })
  }
}
