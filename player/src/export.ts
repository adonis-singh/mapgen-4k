// SPDX-License-Identifier: MPL-2.0
import {strToU8,zipSync} from 'fflate'
import {stringify} from 'yaml'
import type {Chart,Pack,Format} from './types.ts'
const text=(s:string)=>s.replace(/[\r\n]/g,' ').trim()
const smText=(s:string)=>text(s).replace(/[\\:;]/g,'\\$&')
export const filename=(s:string)=>text(s).replace(/[\\/:*?"<>|]/g,'_').replace(/^\.+|[. ]+$/g,'').slice(0,100)||'Map'

function qua(pack:Pack,c:Chart,audio:string,background:string){
  return stringify({
    AudioFile:audio,BackgroundFile:background,SongPreviewTime:Math.round(c.preview),Mode:'Keys'+c.keys,
    Title:pack.song.title,Artist:pack.song.artist,Creator:c.creator,DifficultyName:c.name,
    BPMDoesNotAffectScrollVelocity:true,InitialScrollVelocity:c.initial,
    TimingPoints:c.tempos.map(p=>({StartTime:p.t,Bpm:p.bpm,Signature:p.beats===3?'Triple':'Quadruple'})),
    SliderVelocities:c.velocities.map(v=>({StartTime:v.t,Multiplier:v.multiplier})),
    HitObjects:c.notes.map(n=>({StartTime:Math.round(n.t),Lane:n.lane+1,
      ...(n.end?{EndTime:Math.round(n.end)}:{}),...(n.mine?{Type:'Mine'}:{}),HitSound:n.sound}))
  },{lineWidth:0})
}

function osu(pack:Pack,c:Chart,audio:string,background:string){
  const timing:string[]=[]
  let bpm=c.tempos[0].bpm,speed=c.initial
  // osu! resets inherited speed on each red timing point.
  const changes=[...c.tempos,...c.velocities].sort((a,b)=>a.t-b.t)
  for(let i=0;i<changes.length;){
    const t=changes[i].t
    let red=false
    while(i<changes.length&&changes[i].t===t){
      const event=changes[i++]
      if('bpm' in event){
        bpm=event.bpm
        red=true
        timing.push([t,60000/bpm,event.beats,1,0,70,1,0].join(','))
      }else speed=event.multiplier
    }
    const factor=speed*c.bpm/bpm
    if(!(factor>0))throw new Error('osu!mania cannot represent stopped or reversed scrolling.')
    if(Math.abs(factor-1)>1e-6||!red)timing.push([t,-100/factor,4,1,0,70,0,0].join(','))
  }
  const lines=['osu file format v14','','[General]','AudioFilename: '+audio,'PreviewTime: '+Math.round(c.preview),'Mode: 3',
    '','[Metadata]','Title:'+text(pack.song.title),'Artist:'+text(pack.song.artist),'Creator:'+text(c.creator),'Version:'+text(c.name),
    'BeatmapID:-1','BeatmapSetID:-1','','[Difficulty]','HPDrainRate:5','CircleSize:'+c.keys,'OverallDifficulty:7.5','ApproachRate:5',
    'SliderMultiplier:1.4','SliderTickRate:1','','[Events]']
  if(background)lines.push('0,0,"'+background+'",0,0')
  lines.push('','[TimingPoints]',...timing,'','[HitObjects]')
  for(const n of c.notes){
    if(n.mine)throw new Error('osu!mania cannot represent mines.')
    const x=Math.floor(512*(n.lane+.5)/c.keys)
    lines.push([x,192,Math.round(n.t),n.end?128:1,Number(n.sound)||0,(n.end?Math.round(n.end)+':':'')+'0:0:0:0:'].join(','))
  }
  return lines.join('\r\n')+'\r\n'
}

const gcd=(a:number,b:number):number=>b?gcd(b,a%b):a
function sm(charts:Chart[],pack:Pack,audio:string,background:string){
  const c=charts[0]
  if(charts.some(chart=>chart.keys!==4))throw new Error('StepMania dance-single requires 4 keys.')
  if(charts.some(chart=>chart.audio!==c.audio||JSON.stringify(chart.tempos)!==JSON.stringify(c.tempos)))
    throw new Error('StepMania needs one audio file and timing grid per song.')
  if(c.velocities.some(v=>v.multiplier<=0))throw new Error('This chart has stops or reverse scrolling. Export the original format.')
  const first=Math.min(...charts.map(chart=>chart.notes[0].t))
  const bar=240000/c.tempos[0].bpm
  const grid=c.tempos.map(p=>({...p,beat:0}))
  grid[0].t-=Math.max(0,Math.ceil((grid[0].t-first)/bar))*bar
  for(let i=1;i<grid.length;i++){
    const prev=grid[i-1]
    grid[i].beat=prev.beat+(grid[i].t-prev.t)*prev.bpm/60000
  }
  const lines=['#TITLE:'+smText(pack.song.title)+';','#ARTIST:'+smText(pack.song.artist)+';','#CREDIT:'+smText(c.creator)+';',
    '#MUSIC:'+audio+';','#BACKGROUND:'+background+';','#OFFSET:'+(-grid[0].t/1000)+';','#SAMPLESTART:'+(c.preview/1000)+';',
    '#SAMPLELENGTH:15;','#BPMS:'+grid.map(p=>p.beat+'='+p.bpm).join(',')+';','#STOPS:;']
  for(const [index,chart] of charts.entries()){
    const meter=Math.max(1,Math.round(chart.rating??index+1))
    const slot=['Beginner','Easy','Medium','Hard','Challenge'][Math.min(2,Math.max(0,4-charts.length))+index]??'Edit'
    lines.push('','#NOTES:','dance-single:',smText(chart.name)+':',slot+':',meter+':','0,0,0,0,0:')
    // Quantize simultaneous actions together on StepMania's 48 rows per beat.
    const events=chart.notes.flatMap(n=>[{t:n.t,l:n.lane,kind:n.mine?'M':n.end?'2':'1'},...(n.end?[{t:n.end,l:n.lane,kind:'3'}]:[])])
    events.sort((a,b)=>a.t-b.t)
    const measures=new Map<number,Map<number,string[]>>()
    let segment=0,last=-1,previousTime=-Infinity
    for(const ev of events){
      while(segment+1<grid.length&&grid[segment+1].t<=ev.t)segment++
      const p=grid[segment]
      const tick=ev.t===previousTime?last:Math.max(last+1,Math.round((p.beat+(ev.t-p.t)*p.bpm/60000)*48))
      if(tick>192*10000)throw new Error('Too many measures for StepMania.')
      const measure=Math.floor(tick/192),pos=tick%192
      if(!measures.has(measure))measures.set(measure,new Map())
      const rows=measures.get(measure)!
      const row=rows.get(pos)??['0','0','0','0']
      if(row[ev.l]!=='0')throw new Error('StepMania cannot represent overlapping notes in one lane.')
      row[ev.l]=ev.kind;rows.set(pos,row)
      last=tick;previousTime=ev.t
    }
    for(let i=0;i<=Math.floor(last/192);i++){
      const rows=measures.get(i)
      if(i)lines.push(',')
      let stride=48
      if(rows)for(const pos of rows.keys())stride=gcd(stride,pos)
      for(let j=0;j<192;j+=stride)lines.push(rows?.get(j)?.join('')??'0000')
    }
    lines.push(';')
  }
  return lines.join('\n')+'\n'
}

export async function exportPack(pack:Pack,format:Format){
  const stem=filename(pack.song.title)
  const name=stem+(format==='sm'?' (StepMania).zip':'.'+format)
  if(pack.archive&&!pack.rebuildArchive&&format===(pack.originalFormat??'qp'))return {name,blob:pack.archive}
  const folder=format==='sm'?stem.replace(/;/g,'_')+'/':''
  const entries:Record<string,Uint8Array>={}
  const assets=new Map<string,string>()
  const asset=async(file:string,kind:string)=>{
    if(!file)return ''
    if(assets.has(file))return assets.get(file)!
    const path=kind+assets.size+'.'+file.split('.').pop()
    entries[folder+path]=new Uint8Array(await pack.files[file].arrayBuffer())
    assets.set(file,path)
    return path
  }
  for(const [i,c] of pack.charts.entries()){
    const audio=await asset(c.audio,'audio'),bg=await asset(c.background,'bg')
    if(format==='sm'){
      entries[folder+filename(stem)+'.sm']=strToU8(sm(pack.charts,pack,audio,bg))
      break
    }
    const chartName=(i+1)+' - '+filename(c.name)
    if(format==='qp')entries[chartName+'.qua']=strToU8(qua(pack,c,audio,bg))
    else entries[chartName+'.osu']=strToU8(osu(pack,c,audio,bg))
  }
  if(pack.files['credits.txt'])entries[folder+'credits.txt']=new Uint8Array(await pack.files['credits.txt'].arrayBuffer())
  const bytes=zipSync(entries,{level:0,mtime:new Date(2000,0,1)})
  return {name,blob:new Blob([new Uint8Array(bytes)],{type:'application/zip'})}
}
