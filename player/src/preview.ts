// SPDX-License-Identifier: MPL-2.0
import {Field} from './field.ts'
import {Play} from './score.ts'
import {settings as s,saveSettings} from './store.ts'
import {names,clamp,type Chart,type Note,type Judgement} from './types.ts'
import {node,icon} from './dom.ts'
import type {Skin} from './skin.ts'

function practice(keys:number):Chart {
  const notes:Note[]=[]
  for(let i=0;i<120;i++){
    const t=i*150,lane=i%keys
    const length=i%5===0?Math.min(3,keys-1)*150-20:0
    notes.push({t,lane,end:length>0?t+length:0,mine:false,sound:0})
  }
  return {keys,notes,tempos:[{t:0,bpm:100,beats:4}],velocities:[],initial:1,
    name:'',audio:'',creator:'',background:'',preview:0,duration:18000,
    count:notes.length,holds:notes.filter(n=>n.end).length,
    bpm:100,rating:null,density:[]}
}

export class Preview {
  readonly element=node('aside','settings-preview')
  private canvas=node('canvas')
  private stage=node('div','sample-stage')
  private toggle=node('button','pause-demo')
  private grade=node('select')
  private field!:Field
  private play!:Play
  private observer:ResizeObserver
  private frame=0
  private invalid=false
  private paused=matchMedia('(prefers-reduced-motion: reduce)').matches
  private live=true
  private time=1120
  private last=0
  private flashed=0
  private mode:number
  private skin:Skin
  private badge=node('span','preview-mode')
  private hint=node('small','')
  private drag?:{x:number;y:number;left:number;top:number}
  private move?:(x:number,y:number)=>void

  constructor(keys:number,skin:Skin,host:HTMLElement){
    this.mode=keys
    this.skin=skin
    this.canvas.setAttribute('aria-label','Playfield preview')
    const bar=node('div','preview-title')
    bar.append(node('strong','','Preview'),this.badge,this.toggle)
    this.toggle.onclick=()=>{this.paused=!this.paused;this.sync()}
    const side=node('canvas','side-feedback')
    side.setAttribute('aria-hidden','true')
    this.stage.append(this.canvas,side)
    this.grade.setAttribute('aria-label','Preview judgment')
    names.forEach((v,i)=>this.grade.add(new Option(v,String(i))))
    this.grade.onchange=()=>this.flash()
    const foot=node('div','preview-controls')
    const replay=node('button','replay-demo')
    replay.setAttribute('aria-label','Replay judgment')
    replay.title='Replay judgment'
    replay.append(icon('RotateCcw'))
    replay.onclick=()=>this.flash()
    foot.append(this.grade,replay)
    this.hint.textContent='Drag in the preview to position the judgment.'
    this.hint.hidden=true
    this.element.append(bar,this.stage,foot,this.hint)
    host.append(this.element)
    this.stage.onpointerdown=e=>{
      if(!this.move||e.button!==0)return
      this.stage.setPointerCapture(e.pointerId)
      this.drag={x:e.clientX,y:e.clientY,left:s.judgments.x,top:s.judgments.y}
      this.flash()
    }
    this.stage.onpointermove=e=>{
      if(!this.drag||!this.move)return
      const {x,y,left,top}=this.drag
      const rect=this.field.judgmentCanvas.getBoundingClientRect()
      const a=clamp(Math.round(left+(e.clientX-x)*100/rect.width),0,100)
      const b=clamp(Math.round(top+(e.clientY-y)*100/rect.height),4,96)
      this.move(a,b)
      this.flash()
    }
    this.stage.onlostpointercapture=()=>{this.drag=undefined;saveSettings();this.flash()}
    this.observer=new ResizeObserver(()=>this.refresh())
    this.observer.observe(this.stage)
    this.reset()
    this.sync()
  }
  private reset(){
    this.badge.textContent=this.mode+'K'
    this.time=1120
    this.play=new Play(practice(this.mode),1,false,true,()=>{})
    this.field=new Field(this.canvas,this.play,s,this.skin,true)
    this.flash()
  }
  changeMode(keys:number){
    this.mode=keys
    this.reset()
  }
  position(handler?:(x:number,y:number)=>void){
    this.move=handler
    this.hint.hidden=!handler
    this.stage.classList.toggle('movable',!!handler)
  }
  animate(active:boolean){this.live=active;this.sync()}
  private sync(){
    cancelAnimationFrame(this.frame)
    this.toggle.disabled=!this.live
    this.toggle.replaceChildren(icon(this.paused||!this.live?'Play':'Pause'))
    this.toggle.title=this.paused?'Resume preview':'Pause preview'
    this.toggle.setAttribute('aria-label',this.toggle.title)
    this.last=performance.now()
    this.refresh()
    if(this.live&&!this.paused)this.frame=requestAnimationFrame(this.draw)
  }
  refresh(){
    this.stage.style.setProperty('--preview-dim',String(s.dim/100))
    this.invalid=true
    this.flash()
  }
  flash(which=this.grade.selectedIndex){
    this.grade.selectedIndex=which
    this.flashed=this.time
    const steady=this.paused||!this.live||this.drag
    this.field.hit(0,which as Judgement,-13,this.time-(steady?s.judgments.duration*.25:0))
    if(this.paused||!this.live)this.draw(this.last)
  }
  private draw=(stamp:number)=>{
    if(!this.canvas.closest('dialog[open]'))return
    if(this.invalid){
      this.field.resize()
      this.invalid=false
    }
    if(this.live&&!this.paused){
      this.time+=Math.min(50,Math.max(0,stamp-this.last))
      if(this.time>16500)this.reset()
      if(this.time-this.flashed>Math.max(740,s.judgments.duration+180))this.flash()
      this.frame=requestAnimationFrame(this.draw)
    }
    this.last=stamp
    this.play.tick(this.time)
    this.play.score.combo=128
    this.field.start(this.time)
    this.field.draw(this.time)
  }
  destroy(){
    this.observer.disconnect()
    cancelAnimationFrame(this.frame)
  }
}
