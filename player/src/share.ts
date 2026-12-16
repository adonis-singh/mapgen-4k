// SPDX-License-Identifier: MPL-2.0
import { $, node, icon } from './dom.ts'
import { begin, panel } from './options.ts'
import { unpack } from './store.ts'
import type { Pack } from './types.ts'

type Link = { id: string; revoke: string; expiry: number }
const endpoint = './api/share'
const missing = 'This link has expired or been revoked.'
const address = (id: string, index: number) => new URL('./#share=' + id + '.' + index, location.href).href

export function canShare(pack: Pack) {
  return (
    !pack.song.url &&
    !!pack.archive &&
    pack.originalFormat === 'qp' &&
    pack.charts.every((c) => c.keys === 4 && /^mapgen(?: v\d+)?$/i.test(c.creator))
  )
}

async function request(method: string, headers: Record<string, string>, body?: Blob) {
  const res = await fetch(endpoint, {
    method,
    headers: { 'X-Mapgen': '1', ...headers },
    body,
    cache: 'no-store',
  })
  if (res.ok) return res
  if (res.status === 404) throw Error(missing)
  const reason = res.headers.get('Content-Type')?.startsWith('text/plain') && (await res.text())
  throw Error(reason || 'Unable to reach shared maps.')
}

function dialog(heading: string, title: string) {
  begin(heading)
  const name = node('p', 'export-title', title)
  const detail = node('p', 'share-caption')
  const actions = node('div', 'actions')
  const error = node('small', 'share-message')
  error.setAttribute('role', 'alert')
  $('content').append(name, detail, error, actions)
  const run = async (fn: () => Promise<void>) => {
    error.textContent = ''
    actions.inert = true
    try {
      await fn()
    } catch (e) {
      error.textContent = e instanceof Error ? e.message : String(e)
    } finally {
      actions.inert = false
    }
  }
  function action(label: string, cls: string, fn: () => Promise<void>) {
    const button = node('button', cls, label)
    button.onclick = () => void run(fn)
    actions.append(button)
    return button
  }
  return { name, detail, actions, error, run, action }
}

export function showShare(pack: Pack, index: number) {
  const storage = 'mapgen.share.' + pack.song.id
  const saved: Link | null = JSON.parse(localStorage.getItem(storage) ?? 'null')
  if (saved && saved.expiry <= Date.now()) localStorage.removeItem(storage)
  const { detail, actions, error, action } = dialog('Share map', pack.song.title)
  const url = node('input', 'share-url')
  url.readOnly = true
  url.setAttribute('aria-label', 'Map link')
  url.onclick = () => url.select()
  function linked(link: Link) {
    detail.textContent =
      'Anyone with the link can save the audio and all difficulties until ' +
      new Date(link.expiry).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' }) +
      '.'
    url.value = address(link.id, index)
    error.before(url)
    actions.replaceChildren()
    const revoke = action('Revoke link', 'link revoke', async () => {
      await request('DELETE', { 'X-Mapgen-Share': link.id, 'X-Mapgen-Revoke': link.revoke })
      localStorage.removeItem(storage)
      url.remove()
      actions.replaceChildren()
      create()
      detail.textContent = 'Link revoked. Saved copies still work.'
    })
    revoke.title = 'Saved copies will still work'
    const copy = action('Copy link', 'primary', async () => {
      url.select()
      await navigator.clipboard.writeText(url.value)
      copy.textContent = 'Copied'
    })
    copy.prepend(icon('Copy'))
  }
  function create() {
    detail.textContent =
      'Anyone with the link can save the audio and all difficulties for 7 days. Only share audio you have permission to distribute.'
    const make = action('Create link', 'primary', async () => {
      make.textContent = 'Uploading…'
      try {
        const response = await request(
          'POST',
          {
            'Content-Type': 'application/octet-stream',
            'X-Mapgen-Title': encodeURIComponent(pack.song.title),
          },
          pack.archive,
        )
        const link: Link = await response.json()
        localStorage.setItem(storage, JSON.stringify(link))
        linked(link)
      } finally {
        make.textContent = 'Create link'
      }
    })
  }
  if (saved && saved.expiry > Date.now()) linked(saved)
  else create()
}

export function openShared(install: (pack: Pack, index: number) => Promise<void>) {
  if (!location.hash.startsWith('#share=')) return
  const match = /^#share=([a-f0-9-]{36})\.([0-2])$/.exec(location.hash)
  const { name, detail, error, run, action } = dialog('Shared map', '')
  panel.addEventListener('close', () => history.replaceState(null, '', location.pathname + location.search), {
    once: true,
  })
  if (!match) {
    name.remove()
    error.textContent = 'Invalid map link.'
    return
  }
  const headers = { 'X-Mapgen-Share': match[1] }
  const index = Number(match[2])
  name.textContent = 'Opening map…'
  void run(async () => {
    const res = await request('HEAD', headers)
    const levels = Number(res.headers.get('X-Mapgen-Levels'))
    if (!(index < levels)) throw Error('Invalid map difficulty.')
    name.textContent = decodeURIComponent(res.headers.get('X-Mapgen-Title')!)
    const mb = (Number(res.headers.get('X-Mapgen-Size')) / 1024 ** 2).toFixed(1)
    detail.textContent =
      '4 keys · ' +
      levels +
      (levels === 1 ? ' difficulty' : ' difficulties') +
      ' · ' +
      mb +
      ' MB including audio'
    const add = action('Add to library', 'primary', async () => {
      add.textContent = 'Loading…'
      try {
        const archive = await (await request('GET', headers)).blob()
        const pack = await unpack(await archive.arrayBuffer())
        pack.archive = archive
        if (!canShare(pack) || !pack.charts[index]) throw Error('Invalid shared map.')
        if (!panel.open || !name.isConnected) return
        await install(pack, index)
        panel.close()
      } finally {
        add.textContent = 'Add to library'
      }
    })
  }).then(() => {
    if (error.textContent) name.remove()
  })
}
