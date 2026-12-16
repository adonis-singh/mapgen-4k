// SPDX-License-Identifier: MPL-2.0
import {unzipSync,strFromU8} from 'fflate'
import {quaver,mania,stepmania} from './chart-formats.ts'
import {rating4} from './rating.ts'
import {applyGeneratedScroll} from './scroll.ts'
import {chartFile} from './types.ts'
import type {Chart,Level,Pack,Tempo,Velocity} from './types.ts'

const key=(path:string)=>path.replaceAll('\\','/').replace(/^(\.\/)+/,'').normalize('NFC').toLowerCase()
const audioTypes:Record<string,string>={mp3:'audio/mpeg',ogg:'audio/ogg',wav:'audio/wav',flac:'audio/flac',opus:'audio/ogg',m4a:'audio/mp4',png:'image/png',jpg:'image/jpeg',jpeg:'image/jpeg',webp:'image/webp'}
const ext=(name:string)=>name.toLowerCase().split('.').pop()!
export function extract(bytes:Uint8Array, wanted:(name:string)=>boolean, max:number){
  let size=0
  return unzipSync(bytes,{filter: entry=>{
    if(entry.name.includes('__MACOSX/')||!wanted(key(entry.name)))return false
    size+=entry.originalSize
    if(size>max)throw new Error('This archive is too large to open in the browser.')
    return true
  }})
}
// Older maps encode velocity relative to the current tempo, resetting it on
// each timing point. Convert once so the renderer always sees chart units/ms.
export function normalizeVelocity(tempos:Tempo[],values:Velocity[],base:number){
  const events=[...tempos,...values].sort((a,b)=>a.t-b.t)
  const changes:Velocity[]=[]
  let tempo=tempos[0].bpm,initial=1,previous=NaN
  for(let i=0;i<events.length;){
    const t=events[i].t
    let factor=1
    while(i<events.length&&events[i].t===t){
      const e=events[i++]
      if('bpm' in e)tempo=e.bpm
      else factor=e.multiplier
    }
    const multiplier=factor*tempo/base
    if(Number.isNaN(previous))initial=multiplier
    else if(previous!==multiplier)changes.push({t,multiplier})
    previous=multiplier
  }
  return {initial,velocities:changes}
}
export function levelInfo(c:Chart):Level{
  const {name,creator,keys,audio,background,preview,rating,bpm,duration,count,holds,density}=c
  return {name,creator,keys,audio,background,preview,rating,bpm,duration,count,holds,density}
}
export async function readPack(data:ArrayBuffer):Promise<Pack>{
  const bytes=new Uint8Array(data)
  const archive=extract(bytes,name=>chartFile(name)||/(^|\/)credits\.txt$/.test(name)||Object.hasOwn(audioTypes,ext(name)),384*1024*1024)
  const members=new Map(Object.keys(archive).map(name=>[key(name),name]))
  const files:Record<string,Blob>={}
  let title='',artist=''
  const charts:Chart[]=[]
  for(const [path,real] of members)if(/(^|\/)credits\.txt$/.test(path))files['credits.txt']=new Blob([new Uint8Array(archive[real])],{type:'text/plain'})
  let originalFormat:Pack['originalFormat']
  for(const [path,real] of members){
    if(!chartFile(path))continue
    const format=path.endsWith('.qua')?'qp':path.endsWith('.osu')?'osz':'sm'
    if(originalFormat&&originalFormat!==format)throw new Error('Choose one chart format per pack.')
    originalFormat=format
    const text=strFromU8(archive[real])
    const sources=path.endsWith('.qua')?[quaver(text,real)]:path.endsWith('.osu')?mania(text,real):stepmania(text)
    const file=(filename:string)=>{
      const relative=path.slice(0,path.lastIndexOf('/')+1)+key(filename)
      const found=members.get(relative)??members.get(key(filename))
      if(!found)return ''
      const pathKey=key(found)
      files[pathKey]??=new Blob([new Uint8Array(archive[found])],{type:audioTypes[ext(found)]})
      return pathKey
    }
    for(const src of sources){
      const {keys,notes,tempos}=src
      const audio=file(src.audio)
      if(!audio)throw new Error('Missing audio in '+real)
      const background=src.background?file(src.background):''
      if(!notes.length)throw new Error('This difficulty has no notes.')
      for(const n of notes){
        if(!Number.isFinite(n.t)||Math.abs(n.t)>86_400_000||!Number.isInteger(n.lane)||n.lane<0||n.lane>=keys||!Number.isFinite(n.end)||n.end>86_400_000)throw new Error('Invalid note in '+real)
        if(n.end<=n.t)n.end=0
      }
      notes.sort((a,b)=>a.t-b.t||a.lane-b.lane)
      tempos.sort((a,b)=>a.t-b.t)
      if(!tempos.length||tempos.some(t=>!(t.bpm>0&&t.bpm<100000)||!Number.isFinite(t.t)))throw new Error('Invalid timing points in '+real)
      let {initial,velocities}=src
      velocities.sort((a,b)=>a.t-b.t)
      if(!Number.isFinite(initial)||velocities.some(v=>!Number.isFinite(v.t)||!Number.isFinite(v.multiplier)))throw new Error('Invalid scroll velocity.')
      const duration=notes.reduce((end,n)=>Math.max(end,n.t,n.end),0)
      const density=new Array<number>(70).fill(0)
      const bpmTime=new Map<number,number>()
      for(const [i,t] of tempos.entries()){
        const ms=Math.min(duration,tempos[i+1]?.t??duration)-Math.max(0,t.t)
        bpmTime.set(t.bpm,(bpmTime.get(t.bpm)??0)+Math.max(0,ms))
      }
      const bpm=[...bpmTime].sort((a,b)=>b[1]-a[1])[0][0]
      if(src.relativeSpeed)({initial,velocities}=normalizeVelocity(tempos,velocities,bpm))
      let holds=0,taps=0
      for(const n of notes){
        if(n.mine)continue
        taps++
        if(n.end)holds++
        density[Math.max(0,Math.min(69,Math.floor(n.t*70/Math.max(duration,1))))]++
      }
      if(!taps)throw new Error('This difficulty has no playable notes.')
      if(!charts.length){title=src.title;artist=src.artist}
      charts.push({name:src.name,creator:src.creator,keys,audio,background,
        preview:Math.max(0,src.preview),rating:keys===4?rating4(notes):null,bpm,duration,count:taps,holds,density,notes,tempos,velocities,initial})
    }
  }
  if(!charts.length)throw new Error('Choose a pack containing Quaver, osu!mania or StepMania dance-single charts and audio.')
  charts.sort((a,b)=>a.keys-b.keys||((a.rating??a.count)-(b.rating??b.count)))
  const id=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',data)),b=>b.toString(16).padStart(2,'0')).join('')
  return applyGeneratedScroll({song:{id,title,artist,added:Date.now(),levels:charts.map(levelInfo)},charts,files,originalFormat})
}
