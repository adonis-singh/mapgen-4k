// SPDX-License-Identifier: MPL-2.0
import {parseDocument} from 'yaml'
import type {Chart,Note,Tempo,Velocity} from './types.ts'

export type SourceChart=Omit<Chart,'duration'|'count'|'holds'|'density'|'rating'|'bpm'> & {
  title:string;artist:string;relativeSpeed:boolean
}

export function quaver(text:string,file:string):SourceChart{
  const doc=parseDocument(text,{strict:false,prettyErrors:false,logLevel:'silent'})
  if(doc.errors.length)throw new Error(file+' — '+doc.errors[0].message)
  const raw=doc.toJS({maxAliasCount:15})
  const count=/^Keys([1-9]|10)$/i.exec(raw?.Mode)?.[1]
  if(!count||raw.HasScratchKey)throw new Error('Unsupported key mode in '+file)
  if(raw.TimingGroups&&Object.keys(raw.TimingGroups).length)throw new Error('Independent timing groups are not supported.')
  return {
    keys:Number(count),title:String(raw.Title||file.split('/').pop()!.slice(0,-4)),artist:String(raw.Artist||'Unknown artist'),
    name:String(raw.DifficultyName||'Untitled'),creator:String(raw.Creator||'Unknown'),
    audio:String(raw.AudioFile??''),background:String(raw.BackgroundFile??''),preview:Number(raw.SongPreviewTime??0),
    notes:(raw.HitObjects??[]).map((n:Record<string,unknown>)=>({
      t:Number(n.StartTime??0),lane:Number(n.Lane)-1,end:Number(n.EndTime??0),mine:n.Type==='Mine'||n.Type===1,sound:n.HitSound??0
    })),
    tempos:(raw.TimingPoints??[]).map((p:Record<string,unknown>)=>({
      t:Number(p.StartTime??0),bpm:Number(p.Bpm),beats:p.Signature==='Triple'||p.Signature===3?3:4
    })),
    velocities:(raw.SliderVelocities??[]).map((v:Record<string,unknown>)=>({t:Number(v.StartTime??0),multiplier:Number(v.Multiplier??1)})),
    initial:Number(raw.InitialScrollVelocity??1),relativeSpeed:!raw.BPMDoesNotAffectScrollVelocity
  }
}

export function mania(text:string,file:string):SourceChart[]{
  const fields=new Map<string,string>()
  const blocks=new Map<string,string[]>()
  let section=''
  for(const raw of text.split(/\r?\n/)){
    const line=raw.trim()
    if(!line||line.startsWith('//'))continue
    if(line.startsWith('[')){
      section=line.slice(1,-1)
      blocks.set(section,[])
    }else if(['TimingPoints','HitObjects','Events'].includes(section)){
      blocks.get(section)!.push(line)
    }else if(['General','Difficulty','Metadata'].includes(section)){
      const i=line.indexOf(':')
      if(i>0)fields.set(line.slice(0,i).trim(),line.slice(i+1).trim())
    }
  }
  if(fields.get('Mode')!=='3')return []
  const keys=Number(fields.get('CircleSize'))
  if(!Number.isInteger(keys)||keys<1||keys>10||fields.get('SpecialStyle')==='1')throw new Error('Unsupported osu!mania key mode in '+file)
  const tempos:Tempo[]=[],velocities:Velocity[]=[]
  for(const line of blocks.get('TimingPoints')??[]){
    const [t,len,meter,,,,red]=line.split(',').map(Number)
    if(red===0)velocities.push({t,multiplier:Math.max(.1,Math.min(10,-100/len))})
    else tempos.push({t,bpm:60000/len,beats:meter||4})
  }
  const notes:Note[]=[]
  for(const line of blocks.get('HitObjects')??[]){
    const [x,,time,kind,sample,params]=line.split(',')
    if(!(Number(kind)&129))throw new Error('Only taps and holds are supported in '+file)
    const lane=Math.min(keys-1,Math.floor(Number(x)*keys/512))
    const end=Number(kind)&128?Number(params.split(':')[0]):0
    notes.push({lane,t:Number(time),end,sound:Number(sample),mine:false})
  }
  const bg=blocks.get('Events')?.find(line=>/^(0|Background),/.test(line))
  const background=bg?.match(/^[^,]+,[^,]+,\s*(?:"([^"]+)"|([^,]+))/)
  return [{title:fields.get('TitleUnicode')||fields.get('Title')||file,artist:fields.get('ArtistUnicode')||fields.get('Artist')||'Unknown artist',
    name:fields.get('Version')||'Untitled',creator:fields.get('Creator')||'Unknown',keys,notes,tempos,velocities,
    audio:fields.get('AudioFilename')||'',background:background?.[1]||background?.[2]||'',preview:Number(fields.get('PreviewTime')??0),
    initial:1,relativeSpeed:true}]
}

function timePairs(raw:string){
  const values=new Map<number,number>()
  for(const part of raw.split(',')){
    if(!part.trim())continue
    const [beat,value]=part.split('=').map(Number)
    if(!Number.isFinite(beat)||!(value>=0&&Number.isFinite(value)))throw new Error('Unsupported StepMania timing.')
    values.set(beat,value)
  }
  return values
}
const unescapeTag=(value:string)=>value.replace(/\\([:;\\])/g,'$1').trim()
export function stepmania(text:string):SourceChart[]{
  const meta=new Map<string,string>()
  const difficulties:string[]=[]
  for(const [,key,value] of text.replace(/\/\/[^\n]*/g,'').matchAll(/#(\w+)\s*:((?:\\.|[^\\;])*)\s*;/g)){
    if(key.toUpperCase()==='NOTES')difficulties.push(value)
    else meta.set(key.toUpperCase(),unescapeTag(value))
  }
  const bpms=timePairs(meta.get('BPMS')||'')
  const stops=timePairs(meta.get('STOPS')||meta.get('FREEZES')||'')
  if(!bpms.has(0))throw new Error('StepMania needs a BPM at beat zero.')
  for(const tag of ['WARPS','DELAYS','FAKES'])if(meta.get(tag))throw new Error('Unsupported StepMania timing: '+tag)
  const beats=[...new Set([...bpms.keys(),...stops.keys()])].sort((a,b)=>a-b)
  let time=-1000*Number(meta.get('OFFSET')||0),last=0,period=0
  const tempos:Tempo[]=[],velocities:Velocity[]=[]
  const segments=beats.map(beat=>{
    if(beat<0)throw new Error('Negative StepMania beats are unsupported.')
    time+=(beat-last)*period
    last=beat
    const bpm=bpms.get(beat)
    if(bpm!==undefined){
      if(bpm<=0)throw new Error('Unsupported StepMania BPM.')
      period=60000/bpm
      tempos.push({t:time,bpm,beats:4})
    }
    const start=time
    const pause=1000*(stops.get(beat)||0)
    if(pause){
      velocities.push({t:start,multiplier:0},{t:start+pause,multiplier:1})
      time+=pause
    }
    return {beat,start,time,period}
  })
  const charts:SourceChart[]=[]
  for(const block of difficulties){
    const [mode,description,difficulty,meter,,body]=block.split(/(?<!\\):/)
    if(mode.trim()!=='dance-single')continue
    if(!body)throw new Error('Missing StepMania note data.')
    const notes:Note[]=[],active=new Map<number,Note>()
    let index=0
    for(const [measure,part] of body.split(',').entries()){
      const rows=part.trim().split(/\s+/).filter(Boolean)
      for(const [row,line] of rows.entries()){
        if(!/^[01234M]{4}$/i.test(line))throw new Error('Unsupported StepMania note row: '+line)
        const beat=measure*4+row*4/rows.length
        while(index+1<segments.length&&segments[index+1].beat<=beat)index++
        const seg=segments[index]
        const t=Math.round(beat===seg.beat?seg.start:seg.time+(beat-seg.beat)*seg.period)
        for(let lane=0;lane<4;lane++){
          const action=line[lane].toUpperCase()
          if(action==='0')continue
          if(action==='3'){
            const head=active.get(lane)
            if(!head||t<=head.t)throw new Error('Unmatched StepMania hold end.')
            head.end=t;active.delete(lane);continue
          }
          if(active.has(lane))throw new Error('Overlapping StepMania hold.')
          const note={t,lane,end:0,mine:action==='M',sound:0}
          if(action==='2'||action==='4')active.set(lane,note)
          notes.push(note)
        }
      }
    }
    if(active.size)throw new Error('Unclosed StepMania hold.')
    charts.push({title:meta.get('TITLE')||'Untitled',artist:meta.get('ARTIST')||'Unknown artist',
      name:unescapeTag(description)||difficulty.trim()+' '+meter.trim(),creator:meta.get('CREDIT')||'Unknown',
      audio:meta.get('MUSIC')||'',background:meta.get('BACKGROUND')||'',preview:1000*Number(meta.get('SAMPLESTART')||0),
      keys:4,notes,tempos,velocities,initial:1,relativeSpeed:true})
  }
  return charts
}
