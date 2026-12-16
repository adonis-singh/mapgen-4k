// SPDX-License-Identifier: MPL-2.0
import { $, button, input, toast } from './dom.ts'
import {downloadPack,unpack} from './store.ts'
import type {Format} from './types.ts'

interface Job {
  id: string
  state: 'queued' | 'running' | 'ready' | 'failed'
  stage: string
  ahead: number
  title: string
}

const storeKey = 'mapgen.job'
const outputKey = 'mapgen.output'
const targetsKey = 'mapgen.difficulties'
function clearJob(){
  localStorage.removeItem(storeKey)
  localStorage.removeItem(outputKey)
}
const headers = { 'X-Mapgen': '1' }

async function request(path: string, init?: RequestInit) {
  const opts = new Headers(init?.headers)
  if (HOSTED && path.startsWith('/')) {
    const [, id, file] = path.split('/')
    opts.set('X-Mapgen-Job', id)
    path = file ? '/map.qp' : '/status'
  }
  const res = await fetch('./api/jobs' + path, { cache: 'no-store', ...init, headers: opts })
  if (!res.ok) {
    if (res.status === 404) clearJob()
    const reason = await res.text()
    throw new Error(
      res.headers.get('content-type')?.startsWith('text/plain') && reason
        ? reason
        : 'Map generation is unavailable.',
    )
  }
  return res
}

export function mapMaker(available: () => boolean, install: (file: Blob, select: boolean) => Promise<void>) {
  const dialog = $<HTMLDialogElement>('maker')
  const form = $<HTMLFormElement>('makerForm'),
    file = input('songFile'),
    url = input('videoUrl')
  const picker = button('chooseSong'),
    cancel = button('cancelMap'),
    error = $('makerError')
  const header = $('makeButton').querySelector('span')!
  const target = input('targetQ')
  target.value = localStorage.getItem(targetsKey) ?? ''
  const output = $<HTMLSelectElement>('output')
  const difficulty = form.elements.namedItem('difficulty') as RadioNodeList
  const parts = () => difficulty.value === 'custom' ? target.value.trim().split(/\s*,\s*|\s+/) : []
  const submitLabel = $('makeNow').querySelector('span')!
  function updateLabel() {
    const count = parts().filter(Boolean).length
    submitLabel.textContent = output.value !== 'library' ? 'Make and download' : count > 1 ? 'Make ' + count + ' maps' : 'Make map'
  }
  target.oninput = () => { error.hidden = true; updateLabel() }
  function chooseDifficulty(){
    target.disabled = difficulty.value !== 'custom'
    $('customLevels').hidden = target.disabled
    error.hidden = true
    updateLabel()
  }
  form.querySelectorAll('input[name=difficulty]').forEach(radio=>radio.addEventListener('change',chooseDifficulty))
  output.onchange = updateLabel
  chooseDifficulty()
  let selected: File | undefined,
    youtube = false,
    timer = 0,
    busy = false
  let transfer: AbortController | undefined

  function source(link: boolean) {
    error.hidden = true
    if (!VIDEO_LINKS) return
    youtube = link
    $('localSong').hidden = link
    $('linkedSong').hidden = !link
    button('linkTab').setAttribute('aria-pressed', String(link))
    button('fileTab').setAttribute('aria-pressed', String(!link))
    if (link) url.focus()
  }
  function select(song: File) {
    selected = song
    $('fileName').textContent = song.name
    source(false)
  }
  function progress(active: boolean, stage = '', name = '') {
    busy = active
    $('makerInput').hidden = active
    $('making').hidden = !active
    $('makingTitle').textContent = name
    $('makingStage').textContent = stage
    header.textContent = active ? 'Making map…' : 'Make map'
    error.hidden = true
  }
  function problem(reason: unknown) {
    if (reason instanceof DOMException && reason.name === 'AbortError') return
    const saved = localStorage.getItem(storeKey)
    progress(!!saved)
    error.textContent = reason instanceof Error ? reason.message : String(reason)
    error.hidden = false
    if (saved) {
      $('makingStage').textContent = 'Reopen to retry.'
      header.textContent = 'Check map'
    }
    if (!dialog.open) toast(error.textContent)
  }
  function open(song?: File) {
    if (song && !busy) select(song)
    if (!dialog.open) dialog.showModal()
    if (busy && !error.hidden) void check().catch(problem)
  }
  function schedule() {
    clearTimeout(timer)
    timer = window.setTimeout(() => void check().catch(problem), 1800)
  }
  async function check() {
    const id = localStorage.getItem(storeKey)
    if (!id) {
      progress(false)
      return
    }
    if (!available()) {
      schedule()
      return
    }
    transfer = new AbortController()
    const job: Job = await (await request('/' + id, { signal: transfer.signal })).json()
    transfer = undefined
    if (localStorage.getItem(storeKey) !== id) return
    if (job.state === 'failed') {
      clearJob()
      throw new Error(job.stage)
    }
    progress(true, job.ahead ? `Queued · ${job.ahead} ahead` : job.stage, job.title)
    if (job.state !== 'ready' || !available()) {
      schedule()
      return
    }
    cancel.disabled = true
    try {
      const data = await (await request('/' + id + '/map.qp')).blob()
      if (!available()) {
        schedule()
        return
      }
      const format=localStorage.getItem(outputKey) as Format|'library'|null
      if(format&&format!=='library'){
        const pack=await unpack(await data.arrayBuffer())
        pack.archive=data
        await downloadPack(pack,format)
      }else await install(data, dialog.open)
      clearJob()
      dialog.close()
      progress(false)
      selected = undefined
      $('fileName').textContent = 'Choose a song'
      if (VIDEO_LINKS) url.value = ''
      if(!format||format==='library')toast(job.title + ' added')
      // The completed pack now belongs to this browser. Unclaimed results expire on the server.
      await request('/' + id, { method: 'DELETE', headers }).catch(() => {
        toast(HOSTED ? 'Server copy expires in 15 minutes.' : 'Server copy expires in 24 hours.')
      })
    } finally {
      cancel.disabled = false
    }
  }
  async function submit() {
    if (busy) return
    if (!youtube && !selected) throw new Error('Choose a song file.')
    const maxMB = HOSTED ? 12 : 512
    if (!youtube && selected!.size > maxMB * 1024 * 1024) throw new Error(`Choose a song file up to ${maxMB} MB.`)
    if (youtube && !url.value.trim()) throw new Error('Paste a YouTube video link.')
    const levels = parts()
    if (levels.some(v => !/^(?:\d+(?:\.\d*)?|\.\d+)$/.test(v) || !Number.isFinite(+v) || +v <= 0))
      throw new Error('Enter positive numbers separated by commas or spaces.')
    if (new Set(levels.map(Number)).size !== levels.length)
      throw new Error('Enter each difficulty once.')
    if (HOSTED && (levels.length > 3 || levels.some(v => +v < 1 || +v > 30)))
      throw new Error('Choose up to three difficulties from 1 to 30.')
    if (HOSTED && levels.some(v => (v.split('.')[1]?.length ?? 0) > 3))
      throw new Error('Use up to three decimal places.')
    const params = new URLSearchParams({ level: difficulty.value === 'custom' ? levels.map(Number).join(',') : difficulty.value })
    const title = youtube ? '' : selected!.name.replace(/\.[^.]+$/, '')
    if (!youtube && !HOSTED) params.set('title', title)
    const body = youtube ? JSON.stringify({ url: url.value.trim() }) : selected
    const type = youtube ? 'application/json' : 'application/octet-stream'
    progress(true, youtube ? 'Submitting video…' : 'Uploading song…', youtube ? 'YouTube' : selected!.name)
    transfer = new AbortController()
    try {
      const response = await request('?' + params, {
        method: 'POST',
        body,
        headers: { ...headers, 'Content-Type': type, ...(HOSTED ? {'X-Mapgen-Title': encodeURIComponent(title)} : {}) },
        signal: transfer.signal,
      })
      const job: Job = await response.json()
      if (levels.length) localStorage.setItem(targetsKey,levels.join(', '))
      localStorage.setItem(outputKey,output.value)
      localStorage.setItem(storeKey, job.id)
      await check()
    } finally {
      transfer = undefined
    }
  }
  async function stop() {
    clearTimeout(timer)
    transfer?.abort()
    const id = localStorage.getItem(storeKey)
    if (id) await request('/' + id, { method: 'DELETE', headers })
    clearJob()
    progress(false)
  }
  button('makerClose').onclick = button('continuePlaying').onclick = () => dialog.close()
  if (VIDEO_LINKS) {
    button('fileTab').onclick = () => source(false)
    button('linkTab').onclick = () => source(true)
  }
  picker.onclick = () => file.click()
  file.onchange = () => {
    if (file.files?.[0]) select(file.files[0])
    file.value = ''
  }
  picker.ondragover = () => picker.classList.add('drag')
  picker.ondragleave = () => picker.classList.remove('drag')
  picker.ondrop = () => picker.classList.remove('drag')
  cancel.onclick = () => void stop().catch(problem)
  form.onsubmit = (e) => {
    e.preventDefault()
    void submit().catch(problem)
  }
  function resume() {
    if (!localStorage.getItem(storeKey)) return
    progress(true, 'Checking progress…')
    void check().catch(problem)
  }
  return { dialog, open, resume }
}
