// SPDX-License-Identifier: MPL-2.0
// Copyright (c) Swan & The Quaver Team <support@quavergame.com>. Adapted for Mapgen.
// Local-play port of the uploaded Quaver.Shared gameplay input and hit-object queues.
import {clamp,type Chart,type Note,type Judgement} from './types.ts'

const accuracyPoints=[100,98.25,65,25,-100,-50]
const scorePoints=[100,50,25,10,5,0]
export function judge(delta:number,tail=false):Judgement|-1{
  const d=Math.abs(delta)
  if(tail)return d<=27?0:d<=64.5?1:d<=114?2:d<=190.5?3:-1
  return d<=18?0:d<=43?1:d<=76?2:d<=106?3:d<=127?4:d<=164?5:-1
}
const roundEven=(x:number)=>{
  const y=x*100
  return (Math.abs(y%1)===.5?2*Math.round(y/2):Math.round(y))/100
}
export class Score {
  counts=[0,0,0,0,0,0]
  combo=0
  maxCombo=0
  health=100
  failed=false
  score=0
  accuracy=100
  total=0
  private points=0
  private weighted=0
  private streak=0
  private maxPoints=0
  private healthWeights:number[]
  readonly possible:number
  constructor(possible:number,duration:number,rate:number){
    this.possible=possible
    for(let i=1;i<=possible;i++)this.maxPoints+=100+10*Math.min(15,Math.floor(i/10))
    const d=clamp(possible*1000*rate/duration,2,12)
    this.healthWeights=[.5*(2.68-.14*d),.4*(3.4-.2*d),.2*(2.68-.14*d),-3*(.084*d-.008),-4.5*(.081*d+.028),-6].map(roundEven)
  }
  add(j:Judgement){
    this.counts[j]++
    this.total++
    this.weighted+=accuracyPoints[j]
    this.accuracy=Math.max(0,this.weighted/this.total)
    this.streak=clamp(this.streak+(j===5?-20:j===3?-10:1),0,150)
    this.combo=j===5?0:this.combo+1
    this.maxCombo=Math.max(this.maxCombo,this.combo)
    this.points+=scorePoints[j]+10*Math.floor(this.streak/10)
    this.score=Math.floor(1e6*(this.points/this.maxPoints))
    this.health=clamp(this.health+this.healthWeights[j],0,100)
    if(this.health===0)this.failed=true
  }
}
export const PENDING=0, HOLDING=1, HIT=2, MISSED=3
export interface EventNote extends Note {
  state:number
}
type Hit=(lane:number,j:Judgement,delta:number,t:number,tail:boolean,n:EventNote)=>void
type Due={at:number,n:EventNote,tail:boolean}
export class Play {
  readonly notes:EventNote[]
  readonly lanes:EventNote[][]
  readonly held:(EventNote|undefined)[]
  readonly pressed:Uint8Array
  readonly cursor:Uint32Array
  readonly score:Score
  readonly deadlines:Due[]=[]
  private next=0
  readonly mines:EventNote[][]
  readonly mineCursor:Uint32Array
  readonly errors:number[]=[]
  readonly times:number[]=[]
  readonly judgments:Judgement[]=[]
  readonly health:number[]=[]
  readonly chart:Chart
  readonly rate:number
  readonly auto:boolean
  readonly notify:Hit
  constructor(chart:Chart,rate:number,mirror:boolean,auto:boolean,notify:Hit){
    this.chart=chart;this.rate=rate;this.auto=auto;this.notify=notify
    this.notes=chart.notes.map(n=>({...n,lane:mirror?chart.keys-1-n.lane:n.lane,state:PENDING}))
    this.lanes=Array.from({length:chart.keys},()=>[])
    this.mines=Array.from({length:chart.keys},()=>[])
    this.held=new Array(chart.keys)
    this.pressed=new Uint8Array(chart.keys)
    this.cursor=new Uint32Array(chart.keys)
    this.mineCursor=new Uint32Array(chart.keys)
    for(const n of this.notes){
      if(n.mine){this.mines[n.lane].push(n);continue}
      this.lanes[n.lane].push(n)
      this.deadlines.push({n,at:n.t+(auto?0:127*rate),tail:false})
      if(n.end)this.deadlines.push({n,at:n.end+(auto?0:190.5*rate),tail:true})
    }
    this.deadlines.sort((a,b)=>a.at-b.at||Number(b.tail)-Number(a.tail)||a.n.lane-b.n.lane)
    const actions=this.notes.flatMap(n=>n.end?[n.t,n.end]:[n.t]).sort((a,b)=>a-b)
    let active=0
    for(let i=1;i<actions.length;i++){
      const gap=actions[i]-actions[i-1]
      if(gap<1000)active+=gap
    }
    this.score=new Score(this.deadlines.length,active,rate)
  }
  get done(){return this.next===this.deadlines.length}
  private hit(n:EventNote,j:Judgement,delta:number,t:number,tail:boolean){
    this.score.add(j)
    this.times.push(t)
    this.judgments.push(j)
    this.errors.push(delta)
    this.health.push(this.score.health)
    this.notify(n.lane,j,delta,t,tail,n)
  }
  private start(n:EventNote,j:Judgement,delta:number,t:number){
    this.cursor[n.lane]++
    n.state=j===5?MISSED:n.end?HOLDING:HIT
    if(n.state===HOLDING)this.held[n.lane]=n
    this.hit(n,j,delta,t,false)
    if(n.end&&j===5)this.hit(n,5,NaN,t,true)
  }
  private release(n:EventNote,j:Judgement,delta:number,t:number){
    this.held[n.lane]=undefined
    n.state=j===5?MISSED:HIT
    this.hit(n,j,delta,t,true)
  }
  private checkMines(lane:number,now:number){
    const mines=this.mines[lane]
    let i=this.mineCursor[lane]
    while(i<mines.length && now>=mines[i].t-18*this.rate){
      const m=mines[i]
      if(now<=(m.end||m.t)+18*this.rate){
        if(!this.pressed[lane])break
        m.state=MISSED
        this.hit(m,5,NaN,now,false)
      }
      i++
    }
    this.mineCursor[lane]=i
  }
  tick(now:number){
    const due=this.deadlines
    while(this.next<due.length && (this.auto?due[this.next].at<=now:due[this.next].at<now)){
      const {n,tail,at}=due[this.next++]
      if(tail && n.state===HOLDING){
        if(this.auto)this.pressed[n.lane]=0
        this.release(n,this.auto?0:3,this.auto?0:NaN,at)
      }else if(!tail && n.state===PENDING){
        if(this.auto)this.pressed[n.lane]=n.end?1:0
        this.start(n,this.auto?0:5,this.auto?0:NaN,at)
      }
    }
    if(!this.auto)for(let l=0;l<this.lanes.length;l++)if(this.mines[l].length)this.checkMines(l,now)
  }
  input(lane:number,down:boolean,now:number){
    if(this.auto||this.pressed[lane]===Number(down))return
    this.tick(now)
    this.pressed[lane]=Number(down)
    if(down){
      this.checkMines(lane,now)
      const n=this.lanes[lane][this.cursor[lane]]
      if(!n||this.held[lane])return
      const delta=Math.trunc((now-n.t)/this.rate)
      const j=judge(delta)
      if(j!==-1)this.start(n,j,delta,now)
    }else{
      const n=this.held[lane]
      if(!n)return
      const delta=Math.trunc((now-n.end)/this.rate)
      const j=judge(delta,true)
      this.release(n,j===-1?5:j,delta,now)
    }
  }
  skipTarget(now:number){
    let next=Infinity
    for(let i=0;i<this.lanes.length;i++){
      if(this.held[i])return null
      const n=this.lanes[i][this.cursor[i]]
      if(n)next=Math.min(next,n.t)
    }
    return Number.isFinite(next)&&next-now>8000*this.rate?next-3000*this.rate:null
  }
}
