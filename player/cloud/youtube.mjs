// SPDX-License-Identifier: MPL-2.0
// Only the ID crosses into the generation queue. Discard timestamps,
// playlist parameters and tracking identifiers.
export function videoId(link) {
  if (typeof link !== 'string') return null
  const text = link.trim()
  const raw = text.includes('://') ? text : 'https://' + text
  if (!URL.canParse(raw)) return null
  const u = new URL(raw)
  if (!['https:', 'http:'].includes(u.protocol) || u.username || u.password || u.port) return null
  let id
  if (['youtu.be', 'www.youtu.be'].includes(u.hostname)) id = u.pathname.slice(1)
  if (['youtube.com', 'www.youtube.com', 'm.youtube.com', 'music.youtube.com'].includes(u.hostname)) {
    if (u.pathname === '/watch') id = u.searchParams.get('v')
    else id = u.pathname.match(/^\/(?:shorts|embed|live)\/([^/]+)\/?$/)?.[1]
  }
  return id && /^[\w-]{11}$/.test(id) ? id : null
}
