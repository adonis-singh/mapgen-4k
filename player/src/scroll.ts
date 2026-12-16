// SPDX-License-Identifier: MPL-2.0
// Copyright (c) Swan & The Quaver Team <support@quavergame.com>. Adapted for Mapgen.
import type {Chart,Pack} from './types.ts'
import type {EventNote} from './score.ts'

// Older generated files and IndexedDB packs already encode BPM-driven speed.
// Leave the beat grid intact for timing lines, judgments and conversion.
export function applyGeneratedScroll(pack:Pack):Pack{
  for(const chart of pack.charts){
    if(!/^mapgen(?: v\d+)?$/i.test(chart.creator.trim()))continue
    if(chart.initial===1&&!chart.velocities.length)continue
    chart.initial=1
    chart.velocities=[]
    if(pack.originalFormat!=='sm')pack.rebuildArchive=true
  }
  return pack
}

export class Scroll {
  starts:Float64Array
  values:Float64Array
  slopes:Float64Array
  bars:number[]=[]
  constructor(chart:Chart){
    const changes=chart.velocities
    this.starts=new Float64Array(changes.length+1)
    this.values=new Float64Array(changes.length+1)
    this.slopes=new Float64Array(changes.length+1)
    this.slopes[0]=chart.initial
    for(let i=0;i<changes.length;i++){
      this.starts[i+1]=changes[i].t
      this.values[i+1]=this.values[i]+(changes[i].t-this.starts[i])*this.slopes[i]
      this.slopes[i+1]=changes[i].multiplier
    }
    for(let i=0;i<chart.tempos.length;i++){
      const point=chart.tempos[i],period=point.beats*60000/point.bpm
      const end=Math.min(chart.tempos[i+1]?.t??Infinity,chart.duration+1)
      if(period<80)continue
      const start=point.t+period*Math.max(0,Math.ceil((-1000-point.t)/period))
      for(let t=start;t<end-0.1;t+=period)this.bars.push(this.position(t))
    }
    this.bars.sort((a,b)=>a-b)
  }
  position(t:number){
    let lo=0,hi=this.starts.length
    while(hi-lo>1){
      const mid=(hi+lo)>>1
      if(this.starts[mid]<=t)lo=mid
      else hi=mid
    }
    return this.values[lo]+(t-this.starts[lo])*this.slopes[lo]
  }
}

export function lowerBound(rows:ArrayLike<number>,n:number){
  let lo=0,hi=rows.length
  while(lo<hi){
    const mid=(lo+hi)>>1
    if(rows[mid]<n)lo=mid+1
    else hi=mid
  }
  return lo
}

// A sorted visual interval index handles both forward and reverse velocity.
// The hot path visits only notes intersecting the visible range.
export class Highway extends Scroll {
  objects:{n:EventNote;head:number;tail:number;low:number;high:number}[]
  ends:Float64Array
  constructor(chart:Chart,notes:EventNote[]){
    super(chart)
    this.objects=notes.map(n=>{
      const head=this.position(n.t),tail=n.end?this.position(n.end):head
      return {n,head,tail,low:Math.min(head,tail),high:Math.max(head,tail)}
    }).sort((a,b)=>a.low-b.low)
    let end=-Infinity
    this.ends=Float64Array.from(this.objects,v=>end=Math.max(end,v.high))
  }
}
