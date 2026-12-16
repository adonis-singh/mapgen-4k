// SPDX-License-Identifier: MPL-2.0
import type {Song,Pack,Result,Settings,Sample,Format} from './types.ts'
import {defaults} from './types.ts'
import {applyGeneratedScroll} from './scroll.ts'
import type {SkinFiles,ZipContents} from './skin.ts'

const db=new Promise<IDBDatabase>((resolve,reject)=>{
  const req=indexedDB.open('mapgen-quaver',1)
  req.onupgradeneeded=()=>{
    for(const store of ['packs','songs','scores','skin'])req.result.createObjectStore(store)
  }
  req.onsuccess=()=>resolve(req.result)
  req.onerror=()=>reject(req.error)
})
async function read<T>(store:string,key?:string):Promise<T>{
  const obj=(await db).transaction(store).objectStore(store)
  return new Promise((resolve,reject)=>{
    const req=key?obj.get(key):obj.getAll()
    req.onsuccess=()=>resolve(req.result)
    req.onerror=()=>reject(req.error)
  })
}
async function write(entries:[string,string,unknown][]){
  const tx=(await db).transaction(entries.map(([name])=>name),'readwrite')
  return new Promise<void>((resolve,reject)=>{
    tx.oncomplete=()=>resolve()
    tx.onabort=()=>reject(tx.error)
    for(const [name,id,data] of entries){
      const store=tx.objectStore(name)
      if(data===null)store.delete(id)
      else store.put(data,id)
    }
  })
}
// Store a small copy with the song so the list never opens every audio archive.
async function thumbnail(pack:Pack){
  const {song,files,charts}=pack
  const picture=files[charts[0].background]
  const canvas=document.createElement('canvas'),ctx=canvas.getContext('2d')!
  if(picture){
    const image=await createImageBitmap(picture)
    const scale=Math.min(1,720/Math.max(image.width,image.height))
    canvas.width=Math.max(1,Math.round(image.width*scale))
    canvas.height=Math.max(1,Math.round(image.height*scale))
    ctx.drawImage(image,0,0,canvas.width,canvas.height)
    image.close()
    song.cover=song.wall=canvas.toDataURL('image/webp',.86)
  }else{
    const art=new Image()
    art.src='scape'+(parseInt(song.id.slice(0,4),16)%6)+'.svg'
    await art.decode()
    canvas.width=canvas.height=600
    ctx.drawImage(art,-233,0,1066,600)
    const fade=ctx.createLinearGradient(0,345,0,600)
    fade.addColorStop(0,'transparent')
    fade.addColorStop(1,'#060915')
    ctx.fillStyle=fade
    ctx.fillRect(0,345,600,255)
    ctx.fillStyle='white'
    ctx.font='bold 34px Inter, sans-serif'
    ctx.fillText(song.title,30,508,540)
    ctx.font='22px Inter, sans-serif'
    ctx.fillText(song.artist,30,548,540)
    song.cover=canvas.toDataURL('image/webp',.88)
  }
}
export const library={
  list:()=>read<Song[]>('songs'),
  pack:async(id:string)=>applyGeneratedScroll(await read<Pack>('packs',id)),
  add:async(pack:Pack)=>{
    await thumbnail(pack)
    await write([['songs',pack.song.id,pack.song],['packs',pack.song.id,pack]])
  },
  remove:(id:string)=>write([['songs',id,null],['packs',id,null]]),
  scores:()=>read<Result[]>('scores'),
  score:(r:Result)=>write([['scores',r.id,r]]),
  skin:()=>read<SkinFiles>('skin','local'),
  saveSkin:(files:SkinFiles)=>write([['skin','local',files]]),
  samples:async()=>await read<Sample[]|undefined>('skin','hit-samples')??[],
  saveSamples:(files:Sample[])=>write([['skin','hit-samples',files]])
}
export const settings:Settings=Object.assign(structuredClone(defaults),JSON.parse(localStorage.getItem('options')??'{}'),{auto:false})
export const saveSettings=()=>localStorage.setItem('options',JSON.stringify(settings))

let sequence=0
const waiting=new Map<number,{resolve:(value:any)=>void;reject:(reason:Error)=>void}>()
const importer=new Worker('./import.js?v='+document.documentElement.dataset.build,{type:'module'})
importer.onmessage=({data:{id,error,result}})=>{
  const callback=waiting.get(id)!
  waiting.delete(id)
  if(error) callback.reject(new Error(error))
  else callback.resolve(result)
}
importer.onerror=event=>{
  waiting.forEach(job=>job.reject(new Error(event.message)))
  waiting.clear()
}
function worker<T>(message:object,transfer:Transferable[]=[]):Promise<T>{
  return new Promise((resolve,reject)=>{
    const id=++sequence
    waiting.set(id,{resolve,reject})
    importer.postMessage({id,...message},transfer)
  })
}
export function unpack(bytes:ArrayBuffer,skin:true):Promise<ZipContents>
export function unpack(bytes:ArrayBuffer,skin?:false):Promise<Pack>
export function unpack(bytes:ArrayBuffer,skin=false):Promise<Pack|ZipContents>{
  return worker({bytes,skin},[bytes])
}
export const unpackLoose=(loose:File[])=>worker<Pack>({loose})
export async function downloadPack(pack:Pack,format:Format){
  const link=document.createElement('a')
  if(format==='qp'&&pack.song.url){
    link.href=pack.song.url
    link.download=pack.song.title+'.qp'
  }else{
    const {name,blob}=await worker<{name:string;blob:Blob}>({pack,format})
    link.href=URL.createObjectURL(blob)
    link.download=name
    setTimeout(()=>URL.revokeObjectURL(link.href),30000)
  }
  link.click()
}
export async function fetchPack(song:Song,signal:AbortSignal){
  if(!song.url)return library.pack(song.id)
  const res=await fetch(song.url,{signal,cache:'force-cache'})
  if(!res.ok)throw new Error('Unable to load '+song.title)
  const bytes=await res.arrayBuffer()
  signal.throwIfAborted()
  const pack=await unpack(bytes)
  if(song.id!==pack.song.id)throw new Error('This map changed. Reload the library.')
  pack.song.url=song.url
  return pack
}
