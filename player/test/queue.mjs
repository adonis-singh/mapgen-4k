// SPDX-License-Identifier: MPL-2.0
// Exercise a local Wrangler instance with empty persisted state. No GPU needed.
import assert from 'node:assert/strict'
const origin = 'http://127.0.0.1:8735'
const worker = (action, lease = '', body) =>
  fetch(origin + '/api/gpu/' + action, {
    method: 'POST',
    headers: { Authorization: 'Bearer ' + process.env.GPU_KEY, 'X-Lease': lease },
    body,
  })
const headers = { Origin: origin, 'X-Mapgen': '1' }
const source = 'https://music.youtube.com/watch?v=MnYcgUOvU-Y&list=example'
const submit = (url = source) =>
  fetch(origin + '/api/jobs?level=9,12.5', {
    method: 'POST',
    headers: { ...headers, 'Content-Type': 'application/json' },
    body: JSON.stringify({ url }),
  })
const receipt = (id, method = 'GET', file = 'status') =>
  fetch(origin + '/api/jobs/' + file, { method, headers: { ...headers, 'X-Mapgen-Job': id } })
assert.equal((await submit()).status, 503)
assert.equal((await worker('claim')).status, 204)
assert.equal((await submit('https://youtube.com/playlist?list=example')).status, 400)
const first = await (await submit()).json()
assert.equal((await submit()).status, 429)
const claim = await worker('claim')
assert.equal(claim.headers.get('X-Video'), 'MnYcgUOvU-Y')
assert.equal(claim.headers.get('X-Levels'), '9,12.5')
assert.equal((await claim.arrayBuffer()).byteLength, 0)
assert.equal((await worker('claim')).status, 204)
assert.equal((await receipt(first.id, 'DELETE')).status, 204)
assert.equal((await receipt(first.id)).status, 404)
const payload = new Uint8Array(2 * 1024 * 1024 + 777).fill(99)
const second = await (
  await fetch(origin + '/api/jobs?level=10', {
    method: 'POST',
    headers: { ...headers, 'X-Mapgen-Title': 'Example', 'Content-Type': 'application/octet-stream' },
    body: payload,
  })
).json()
const file = await worker('claim')
assert.deepEqual(new Uint8Array(await file.arrayBuffer()), payload)
assert.equal((await worker('finish', file.headers.get('X-Lease'), payload)).status, 204)
assert.deepEqual(new Uint8Array(await (await receipt(second.id, 'GET', 'map.qp')).arrayBuffer()), payload)
assert.equal((await receipt(second.id, 'DELETE')).status, 204)
const third = await (await fetch(origin+'/api/jobs', {
  method:'POST', headers:{...headers,'Content-Type':'application/json'}, body:JSON.stringify({url:source})
})).json()
const automatic = await worker('claim')
assert.equal(automatic.headers.get('X-Levels'),'auto')
assert.equal((await receipt(third.id, 'DELETE')).status, 204)
assert.equal((await submit()).status, 429)
console.log(
  'PASS offline, single video, single lease, cancellation, multi-chunk upload and return, hourly quota',
)
