// SPDX-License-Identifier: MPL-2.0
import {Play} from './score.ts'
import {Field} from './field.ts'
import {clamp,clock,names,grade,displayScore,type Chart,type Song,type Result} from './types.ts'
import {settings as s,saveSettings} from './store.ts'
import {rating4} from './rating.ts'
import {$,node,toast,rateText} from './dom.ts'
import type {Sound} from './audio.ts'
import type {Skin} from './skin.ts'

const keyPresses=new Float64Array(80).fill(-Infinity)
// One atlas canvas per numeric readout. Retain the text for accessibility.
class NumberDisplay {
  element:HTMLElement
  private digits=new Map<string,ImageBitmap>()
  private canvas?:HTMLCanvasElement
  private label:HTMLElement
  private value=''
  constructor(id:string,skin:Skin,style:'score'|'song-time',chars:string){
    this.element=$(id)
    this.label=node('span')
    this.element.replaceChildren(this.label)
    for(const c of '0123456789'+chars){
      const texture=skin.images.get('shared/'+style+'-'+({'.':'decimal','%':'percent','−':'minus',':':'colon'}[c]??c))
      if(!texture)return
      this.digits.set(c,texture)
    }
    this.canvas=node('canvas')
    this.canvas.height=this.digits.get('0')!.height
    this.canvas.setAttribute('aria-hidden','true')
    this.label.className='screenreader'
    this.element.append(this.canvas)
  }
  set(text:string){
    if(text===this.value)return
    this.value=text
    this.label.textContent=text
    if(!this.canvas)return
    const ctx=this.canvas.getContext('2d')!
    const frames=Array.from(text,c=>this.digits.get(c)!)
    const width=frames.reduce((n,f)=>n+f.width,0)
    if(this.canvas.width!==width)this.canvas.width=width
    else ctx.clearRect(0,0,width,this.canvas.height)
    let x=0
    for(const f of frames){ctx.drawImage(f,x,0);x+=f.width}
  }
}

export class Session {
  field:Field
  play:Play
  sound:Sound
  preview:boolean
  song:Song
  index:number
  private end:(result:Result)=>void
  private frame=0
  private pos=0
  private lastCount=-1
  private nextTime=0
  private fpsStart=0
  private frames=0
  private pressIndex=0
  private barValue=-1
  private progressWidth=window.innerWidth*window.devicePixelRatio
  private lastRank?:string
  private lastHealth=-1
  private lastKps=0
  private lastGrades=new Uint32Array(names.length)
  private done=false
  private lastSecond=Infinity
  private status:HTMLElement[]
  private prevBubbles=0
  private points:NumberDisplay
  private accuracy:NumberDisplay
  private elapsed:NumberDisplay
  private remaining:NumberDisplay
  private skin:Skin
  private lastPointer=0
  private introStart=0
  private startAt=0
  private skip:number|null=null
  private pointers=new Map<number,number>()
  paused=false
  constructor(chart:Chart,song:Song,index:number,sound:Sound,skin:Skin,preview:boolean,finish:(r:Result)=>void){
    this.skin=skin
    this.points=new NumberDisplay('points',skin,'score','')
    this.accuracy=new NumberDisplay('accuracy',skin,'score','.%')
    this.elapsed=new NumberDisplay('elapsed',skin,'song-time',':')
    this.remaining=new NumberDisplay('remaining',skin,'song-time',':−')
    this.sound=sound;this.preview=preview;this.song=song;this.index=index;this.end=finish
    this.play=new Play(chart,s.rate,s.mirror,s.auto||preview,(l,j,delta,t,tail)=>{
      this.field.hit(l,j,delta,t)
      if(j!==5)this.sound.strike(chart.keys,l,tail)
      if(j===5 && this.play.score.maxCombo>20 && this.play.judgments.at(-2)!==5)this.sound.hit('combobreak')
    })
    this.field=new Field($('field'),this.play,s,skin)
    $('game').style.setProperty('--shade',String(s.dim/100))
    $('game').classList.toggle('preview',preview)
    $('game').classList.remove('paused','showPointer')
    $('paused').hidden=true
    $('skip').hidden=true
    $('judgements').replaceChildren()
    this.status=names.map(name=>{
      const row=node('div')
      const value=node('b','','0')
      row.append(node('span','',name),value)
      $('judgements').append(row)
      return value
    })
    this.applyHud()
    const intro=$('intro')
    intro.hidden=false
    intro.querySelector('strong')!.textContent=song.title
    intro.querySelector('span')!.textContent=song.artist+' · '+chart.name
    $('nowPlaying').querySelector('strong')!.textContent=song.title
    $('nowPlaying').querySelector('span')!.textContent=chart.keys+'K  /  '+chart.name+'  /  '+rateText(s.rate)
    $('rating').textContent=chart.rating===null?chart.keys+'K':(s.rate===1?chart.rating:rating4(chart.notes,s.rate)).toFixed(2)+'  ·  '+chart.keys+'K'
    $('bubbles').replaceChildren()
    $('kps').textContent='0 KPS'
    $('fps').textContent=''
    $('pauseTitle').textContent=song.title+' · '+chart.name
    keyPresses.fill(-Infinity)
    const canvas=this.field.canvas
    canvas.onpointerdown=e=>{
      if(this.paused||this.play.auto||e.button!==0)return
      const lane=this.field.laneAt(e.clientX)
      if(lane<0||lane>=chart.keys)return
      canvas.setPointerCapture(e.pointerId)
      this.pointers.set(e.pointerId,lane)
      this.input(lane,true,e.timeStamp)
    }
    canvas.onpointerup=canvas.onpointercancel=e=>{
      const lane=this.pointers.get(e.pointerId)
      if(lane!==undefined){this.pointers.delete(e.pointerId);this.input(lane,false,e.timeStamp)}
    }
    this.startAt=-3000*s.rate
    this.introStart=this.startAt
    this.field.start(this.startAt)
    this.sound.play(this.startAt,s.rate)
    this.frame=requestAnimationFrame(this.draw)
  }
  get id(){return this.song.id+'-'+this.index}
  get offset(){return s.globalOffset*this.play.rate-(s.mapOffsets[this.id]??0)}
  private input(lane:number,down:boolean,stamp:number){
    if(this.paused||this.done||this.play.auto)return
    if(down)keyPresses[this.pressIndex++%keyPresses.length]=stamp
    this.play.input(lane,down,this.sound.clock.at(stamp)+this.offset)
    this.field.press(lane,down)
  }
  key(e:KeyboardEvent,down:boolean){
    const l=s.keys[this.play.chart.keys].indexOf(e.code)
    if(l>=0&&!this.play.auto){
      if(!e.repeat)this.input(l,down,e.timeStamp)
      return true
    }
    return false
  }
  changeSpeed(amount:number){
    const k=this.play.chart.keys
    s.speed[k]=clamp(Math.round((s.speed[k]+amount)*10)/10,5,100)
    saveSettings();toast('Scroll speed  '+s.speed[k].toFixed(1))
  }
  changeOffset(amount:number){
    s.mapOffsets[this.id]=amount===0?0:clamp((s.mapOffsets[this.id]??0)+amount,-400,400)
    saveSettings();toast('Map offset  '+s.mapOffsets[this.id]+' ms')
  }
  skipIntro(){
    if(this.paused||this.skip===null)return
    this.sound.play(this.skip-this.offset,this.play.rate)
    this.skip=null
    $('skip').hidden=true
  }
  movePointer(){
    this.lastPointer=performance.now()
    $('game').classList.add('showPointer')
  }
  pause(){
    if(this.paused||this.done)return
    this.paused=true
    cancelAnimationFrame(this.frame)
    this.pos=this.sound.time()
    this.sound.stop()
    this.pointers.clear()
    this.play.pressed.fill(0)
    $('paused').hidden=false
    $('game').classList.add('paused')
    $('paused').querySelector<HTMLButtonElement>('[data-action=resume]')!.focus()
    $('pauseStat').textContent=clock(Math.max(0,this.pos))+' / '+clock(this.play.chart.duration)+'  ·  '+this.play.score.accuracy.toFixed(2)+'%  ·  '+this.play.score.combo+'×'
  }
  async resume(){
    if(!this.paused||this.done)return
    await this.sound.unlock()
    if(this.done)return
    this.paused=false
    $('game').classList.remove('paused')
    $('paused').hidden=true
    this.field.resize()
    this.sound.play(this.pos,this.play.rate)
    this.frame=requestAnimationFrame(this.draw)
  }
  resize(){
    this.progressWidth=window.innerWidth*window.devicePixelRatio
    this.applyHud()
    this.barValue=-1
    this.field.resize()
    if(this.paused)this.field.draw(this.pos+this.offset)
  }
  private applyHud(){
    $('judgements').hidden=!s.hud.totals
    this.status.forEach((value,i)=>value.parentElement!.style.setProperty('--color',s.judgments.colors[i]))
    $('bubbles').hidden=!s.bubbles
    if(!s.bubbles){
      $('bubbles').replaceChildren()
      this.prevBubbles=this.play.judgments.length
    }
    $('fps').hidden=!s.fps
  }
  stop(){
    this.done=true;cancelAnimationFrame(this.frame)
    this.sound.stop()
    const c=this.field.canvas
    c.onpointerdown=c.onpointerup=c.onpointercancel=null
    $('paused').hidden=true
  }
  private draw=(stamp:number)=>{
    if(this.done||this.paused)return
    const raw=this.sound.time(),now=performance.now(),offset=this.offset,ms=raw+offset
    const p=this.play,score=p.score
    p.tick(ms)
    this.field.draw(this.sound.clock.visualAt(stamp,now)+offset)
    if(score.total!==this.lastCount){
      this.lastCount=score.total
      this.points.set(displayScore(score.score))
      this.accuracy.set(score.accuracy.toFixed(2)+'%')
      const rank=score.total?grade(score.accuracy):''
      if(rank!==this.lastRank){
        this.lastRank=rank
        const gradeUrl=this.skin.urls.get('shared/grade-small-'+rank.toLowerCase())
        $('grade').textContent=rank
        $('grade').style.backgroundImage=gradeUrl?'url("'+gradeUrl+'")':''
        $('grade').classList.toggle('grade-sprite',!!gradeUrl)
      }
      if(score.health!==this.lastHealth){
        this.lastHealth=score.health
        $('hp').firstElementChild!.setAttribute('style','transform:scaleY('+score.health/100+')')
        $('hp').classList.toggle('low',score.health<30)
      }
      for(let i=0;i<names.length;i++){
        if(this.lastGrades[i]===score.counts[i])continue
        this.lastGrades[i]=score.counts[i]
        this.status[i].textContent=String(score.counts[i])
      }
      if(s.bubbles){
        const el=$('bubbles')
        for(let i=this.prevBubbles;i<p.judgments.length;i++){
          const j=p.judgments[i]
          if(j<2)continue
          const b=node('i')
          b.style.background=s.judgments.colors[j];el.prepend(b)
          if(el.childElementCount>15)el.lastElementChild!.remove()
        }
      }
      this.prevBubbles=p.judgments.length
    }
    if(!s.noFail&&score.failed&&!p.auto)return this.finish(true,ms)
    if(ms>p.chart.duration+Math.min(1500*Math.max(p.rate,1),Math.max(800*p.rate,this.sound.duration-p.chart.duration)) && p.done)return this.finish(false,ms)
    const ratio=clamp(ms/Math.max(1,p.chart.duration),0,1)
    // The full-width progress bar only changes when another pixel is visible.
    const progress=Math.round(ratio*this.progressWidth)
    if(progress!==this.barValue){
      $('progress').style.transform='scaleX('+ratio+')'
      this.barValue=progress
    }
    if(now>this.nextTime){
      this.nextTime=now+100
      if(now-this.lastPointer>1300)$('game').classList.remove('showPointer')
      const second=Math.floor(Math.max(0,ms/p.rate)/1000)
      if(second!==this.lastSecond){
        this.lastSecond=second
        this.elapsed.set(clock(second*1000))
        this.remaining.set('−'+clock(Math.max(0,p.chart.duration/p.rate-second*1000)))
      }
      let keys=0
      for(const stamp of keyPresses)if(stamp>now-1000)keys++
      if(keys!==this.lastKps){this.lastKps=keys;$('kps').textContent=keys+' KPS'}
      this.skip=p.skipTarget(ms)
      $('skip').hidden=this.skip===null
      const count=Math.ceil(-raw/p.rate/1000)
      $('intro').hidden=raw>=-520*p.rate || this.introStart>0
      if(count>0)$('intro').querySelector('b')!.textContent=String(Math.min(3,count))
    }
    if(s.fps){
      this.frames++
      if(now-this.fpsStart>=500){
        $('fps').textContent=Math.round(1000*this.frames/(now-this.fpsStart))+' FPS'
        this.frames=0;this.fpsStart=now
      }
    }
    this.frame=requestAnimationFrame(this.draw)
  }
  private finish(failed:boolean,ms:number){
    this.stop()
    const p=this.play,sc=p.score
    this.end({id:crypto.randomUUID(),songId:this.song.id,index:this.index,date:Date.now(),accuracy:sc.accuracy,score:sc.score,combo:sc.maxCombo,counts:sc.counts,errors:p.errors,times:p.times,judgments:p.judgments,health:p.health,failed,rate:p.rate,mirror:s.mirror,noFail:s.noFail,auto:p.auto,progress:clamp(ms/p.chart.duration,0,1)})
  }
}
