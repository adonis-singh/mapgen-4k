// SPDX-License-Identifier: MPL-2.0
// Mapgen's 4K QSS kernel (mapgen/qss_v7.cpp), evaluated once per imported chart.
import {clamp, type Note} from './types.ts'

export function rating4(notes:Note[], rate=1): number {
  const nodes:{t:number,end:number,mask:number,next:number,dt:number,kind:number,strain:number}[]=[]
  const hands=[-1,-1]
  let length=0, count=0
  for(const n of notes){
    if(n.mine) continue
    const t=n.t/rate, end=Math.max(0,n.end)/rate, h=n.lane>>1, bit=1<<(n.lane&1)
    count++
    length=Math.max(length,t,end)
    const previous=nodes[hands[h]]
    if(previous && t-previous.t<=8){previous.mask|=bit;continue}
    if(previous)previous.next=nodes.length
    hands[h]=nodes.length
    nodes.push({t,end,mask:bit,next:-1,dt:0,kind:0,strain:1})
  }
  if(!length || nodes.length<2)return 0
  const nps=1000*count/length, floor=nps<1?.4:nps<4?.266*nps+.134:1
  const params=[[30,230,55,1.13],[40,320,68,1.17],[40,330,70,1.14],[30,230,56,1.13]]
  for(const cur of nodes){
    if(cur.next<0)continue
    const next=nodes[cur.next]
    cur.dt=next.t-cur.t
    cur.kind=cur.mask===next.mask?2:cur.mask!==3 && next.mask!==3?1:(cur.mask&next.mask)?3:4
    const [min,max,weight,power]=params[cur.kind-1]
    cur.strain=cur.dt>=max?floor:1+(weight-1)*(1-(cur.dt-min)/(max-min))**power
  }
  let roll=0,jack=0,total=0,finish=0
  for(const cur of nodes){
    finish=Math.max(finish,cur.t,cur.end)
    const next=nodes[cur.next]
    let used=false
    if(cur.kind===1 && next.kind===1 && nodes[next.next].mask===cur.mask){
      const ratio=Math.max(cur.dt,next.dt)/Math.min(cur.dt,next.dt)
      if(ratio>=2){cur.strain*=(1-roll*.4/14)/(1+(ratio-1)*.25);roll=Math.min(14,roll+1);used=true}
    }
    if(!used)roll=Math.max(0,roll-1)
    if(cur.kind===2 && next.kind===2){
      cur.strain*=(1-.25*clamp((176.4-cur.dt)/88.2,0,1))*(1-.7*jack/6)
      jack=Math.min(6,jack+1)
    }else jack=0
    if(cur.end>cur.t){
      let ln=1+.6*(1-clamp((153.7-cur.end+cur.t)/60,0,1))
      if(next && next.t<cur.end-42 && next.t>=cur.t+42)ln*=next.end>cur.end+42?1:next.end>0?1.3:1.05
      cur.strain*=ln
    }
    total+=cur.strain
  }
  const base=total/nodes.length,bins:number[]=[]
  let index=0
  for(let t=nodes[0].t;t<finish;t+=1000){
    const first=index
    let sum=0
    while(index<nodes.length && nodes[index].t<t+1000)sum+=nodes[index++].strain
    bins.push(index===first?0:sum/(index-first))
  }
  const top=Math.floor(.4*bins.length)
  if(!top)return bins.length?base:0
  bins.sort((a,b)=>b-a)
  const cutoff=bins.slice(0,top).reduce((a,b)=>a+b)/top
  const occupied=bins.filter(x=>x>0)
  const cont=occupied.reduce((v,x)=>v+Math.sqrt(x/cutoff),0)/occupied.length
  const mod=cont>.85?clamp(1-(cont-.85)/.15*.10,.90,1):clamp(1.05-(cont-.6)/.25*.05,1,1.05)
  return base*mod*clamp(.75+.25*Math.sqrt(bins.length*cont/60),.75,1)
}
