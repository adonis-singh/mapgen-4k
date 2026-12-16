// SPDX-License-Identifier: MPL-2.0
export interface Note {
  t: number
  lane: number
  end: number
  mine: boolean
  sound: number
}
export interface Tempo { t: number; bpm: number; beats: number }
export interface Velocity { t: number; multiplier: number }
export interface Level {
  name: string
  creator: string
  keys: number
  audio: string
  background: string
  preview: number
  rating: number | null
  bpm: number
  duration: number
  count: number
  holds: number
  density: number[]
}
export interface Chart extends Level {
  notes: Note[]
  tempos: Tempo[]
  velocities: Velocity[]
  initial: number
}
export interface Song {
  id: string
  title: string
  artist: string
  levels: Level[]
  added: number
  theme?: number
  cover?: string
  playOnly?: boolean
  wall?: string
  slug?:string
  url?: string
  replaces?: string[]
  sameNotesAs?: string
}
export interface Pack {
  song: Song
  charts: Chart[]
  files: Record<string, Blob>
  archive?: Blob
  rebuildArchive?: boolean
  originalFormat?: Format
}
export const formats={qp:'Quaver',osz:'osu!mania',sm:'StepMania'}
export type Format=keyof typeof formats
export const chartFile=(name:string)=>/\.(qua|osu|sm)$/i.test(name)
export const packFile=(name:string)=>/\.(qp|osz|zip)$/i.test(name)
export type Judgement = 0|1|2|3|4|5
export const names = ['Marvelous','Perfect','Great','Good','Okay','Miss']
export const colors = ['#ffffc8','#ffff00','#42ef74','#20b6ff','#f65aff','#ff525e']
export type Palette = {tap:string[];hold:string[];linked:boolean}
export type Sample = {id:string;file:File}
export type JudgmentStyle = {
  enabled:boolean; x:number; y:number; size:number; opacity:number; duration:number
  motion:'pop'|'rise'|'fade'|'still'; face:'italic'|'bold'|'compact'
  labels:string[]; colors:string[]; visible:boolean[]; useSkin:boolean
}
export const defaultLanes=(count:number)=>Array.from({length:count},(_,i)=>
  i*2===count-1?'#ffda78':Math.min(i,count-1-i)%2?'#76d6ff':'#f7faff')
function perMode<T>(init:(keys:number)=>T):Record<number,T>{
  return Object.fromEntries(Array.from({length:10},(_,i)=>[i+1,init(i+1)]))
}
export type Settings = {
  keys: Record<number, string[]>
  speed: Record<number,number>
  up: boolean
  globalOffset: number
  visualOffset: number
  mapOffsets: Record<string,number>
  master: number
  music: number
  sfx: number
  dim: number
  scale: number
  hits: boolean
  voices: {tap:string; release:string; volume:number; pitch:number; lanes:Record<number,string[]>}
  notes: {palettes:Record<number,Palette>; useSkin:boolean; brightness:number}
  judgments: JudgmentStyle
  rightHud: 'none'|'both'|'combo'|'judgments'
  hud: {combo:boolean; comboY:number; meter:boolean; meterY:number; totals:boolean}
  lines: boolean
  fps: boolean
  showKeys: boolean
  bubbles: boolean
  rate: number
  mirror: boolean
  noFail: boolean
  auto: boolean
  skin: boolean
  tuned?: import("./calibrate.ts").Measurement | null
}
export const defaults: Settings = {
  keys:{1:['Space'],2:['KeyA','KeyL'],3:['KeyA','Space','KeyL'],4:['KeyA','KeyS','KeyK','KeyL'],
    5:['KeyA','KeyS','Space','KeyK','KeyL'],6:['KeyA','KeyS','KeyD','KeyJ','KeyK','KeyL'],
    7:['KeyA','KeyS','KeyD','Space','KeyJ','KeyK','KeyL'],
    8:['KeyA','KeyS','KeyD','KeyF','KeyJ','KeyK','KeyL','Semicolon'],
    9:['KeyA','KeyS','KeyD','KeyF','Space','KeyJ','KeyK','KeyL','Semicolon'],
    10:['CapsLock','KeyA','KeyS','KeyD','KeyF','KeyJ','KeyK','KeyL','Semicolon','Quote']},
  speed:{1:15,2:15,3:15,4:25.5,5:15,6:15,7:15,8:15,9:15,10:15},
  up:false, globalOffset:0, visualOffset:0, mapOffsets:{},master:19, music:18, sfx:20,
  voices:{tap:'default',release:'off',volume:100,pitch:0,lanes:perMode(n=>Array(n).fill('tap'))},
  notes:{palettes:perMode(n=>({tap:defaultLanes(n),hold:defaultLanes(n),linked:true})),useSkin:true,brightness:85},
  judgments:{enabled:true,x:50,y:64,size:100,opacity:100,duration:410,motion:'pop',face:'italic',
    labels:[...names],colors:[...colors],visible:names.map(()=>true),useSkin:true},
  rightHud:'none',hud:{combo:true,comboY:44,meter:true,meterY:56,totals:true},
  dim:50, scale:100, hits:true,lines:true,fps:false,showKeys:true,bubbles:true,
  rate:1,mirror:false,noFail:false,auto:false,skin:false,tuned:null
}
export const clamp=(n:number,a:number,b:number)=>Math.max(a,Math.min(n,b))
export const keyName=(key:string)=>key.replace(/^Key|^Digit/,'').replace('Semicolon',';').replace('Quote',"'").replace('Backquote','`').replace('Space','SPC').replace('Arrow','')
export const clock=(ms:number)=>Math.floor(ms/60000)+':'+String(Math.floor(ms/1000)%60).padStart(2,'0')
export const difficultyColor=(n:number|null)=>n===null?'#dce4ec':n<1?'#d1fffa':n<2.5?'#5eff75':n<10?'#5ec4ff':n<20?'#f5b25b':n<30?'#f9645d':n<40?'#d761eb':n<50?'#7b61eb':'#b7b7b7'
export const grade=(a:number)=>a>=100?'X':a>=99?'SS':a>=95?'S':a>=90?'A':a>=80?'B':a>=70?'C':'D'
export const displayScore=(score:number)=>score.toString().padStart(7,'0')
export type Result = {
  id:string; songId:string; index:number; date:number; accuracy:number; score:number; combo:number
  counts:number[]; errors:number[]; times:number[]; judgments:number[]; health:number[]; failed:boolean
  rate:number; mirror:boolean; noFail:boolean; auto:boolean; progress:number
}
