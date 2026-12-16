// SPDX-License-Identifier: MPL-2.0
// Copyright (c) Swan & The Quaver Team <support@quavergame.com>. Adapted for Mapgen.
// Geometry and timing adapted from GameplayPlayfieldKeys, SkinKeys, and
// TimingGroupControllerKeys in the supplied Quaver client. Units are skin pixels.
import {clamp,keyName,type Judgement,type JudgmentStyle,type Settings} from './types.ts'
import {HIT,HOLDING,MISSED,Play} from './score.ts'
import {Highway,lowerBound} from './scroll.ts'
import type {Skin} from './skin.ts'

const hitColor=(delta:number)=>delta<=-10?'#09a5c8':delta>=10?'#ff98a4':'#fff'
const pop=(age:number,ms:number)=>Math.pow(2,-10*age/ms)
const font='"Exo 2", Inter, sans-serif'
const bases=[0,125,105,95,85,78,67,58,51,46,41]
type Region={ctx:CanvasRenderingContext2D;atlas:HudAtlas;w:number;h:number}

export class Field {
  canvas:HTMLCanvasElement
  ctx:CanvasRenderingContext2D
  play:Play
  settings:Settings
  skin:Skin
  path:Highway
  private lanes!:Region
  private side?:Region
  private combo!:Region
  private judgment!:Region
  get judgmentCanvas(){return this.judgment.ctx.canvas}
  private count:number
  private width:number
  private laneWidth:number
  private receptor=0
  private noteHeight=0
  private height=768
  private laneColors:string[]=[]
  private holdColors:string[]=[]
  private flashes:Float64Array
  private bodies:CanvasGradient[]=[]
  private heads:(ImageBitmap|undefined)[]=[]
  private lnHeads:(ImageBitmap|undefined)[]=[]
  private tails:(ImageBitmap|undefined)[]=[]
  private body:(ImageBitmap|undefined)[]=[]
  private up:(ImageBitmap|undefined)[]=[]
  private down:(ImageBitmap|undefined)[]=[]
  private background?:ImageBitmap
  private line?:ImageBitmap
  private holder:HTMLElement
  private mask:CanvasGradient|null=null
  private digits:ImageBitmap[]=[]
  private bursts:(ImageBitmap|undefined)[]=[]
  private lastJudged=-Infinity
  private judgement:Judgement=0
  private playStart=0
  private errors:Float32Array=new Float32Array(64)
  private errorTimes:Float64Array=new Float64Array(64).fill(-Infinity)
  private errorIndex=0
  private flashJ:Judgement[]=[]
  private demo:boolean
  constructor(canvas:HTMLCanvasElement,game:Play,settings:Settings,skin:Skin,demo=false){
    this.demo=demo
    this.canvas=canvas;this.play=game;this.settings=settings;this.skin=skin
    this.holder=canvas.parentElement!
    this.ctx=canvas.getContext('2d',{alpha:false,desynchronized:true})!
    this.path=new Highway(game.chart,game.notes)
    this.count=game.chart.keys
    this.laneWidth=bases[this.count]
    this.width=this.count*this.laneWidth
    this.flashes=new Float64Array(this.count).fill(-Infinity)
    this.resize()
  }
  resize(){
    const {skin,settings:s,count}=this
    const palette=s.notes.palettes[count]
    this.laneColors=palette.tap
    this.holdColors=palette.linked?palette.tap:palette.hold
    const img=(name:string)=>skin.images.get(count+'/'+name)
    const note=(name:string)=>s.notes.useSkin?img(name):undefined
    const digits=Array.from({length:10},(_,i)=>skin.images.get('shared/combo-'+i))
    this.digits=digits.every(d=>d!==undefined)?digits:[]
    this.bursts=['marv','perf','great','good','okay','miss'].map(id=>
      s.judgments.useSkin?skin.images.get('shared/judge-'+id):undefined)
    this.background=img('stage-bgmask')
    this.line=img('stage-timingbar')
    for(let i=0;i<count;i++){
      const n=i+1
      this.heads[i]=note('note-hitobject-'+n)
      this.lnHeads[i]=note('note-holdhitobject-'+n)??this.heads[i]
      this.tails[i]=note('note-holdend-'+n)
      this.body[i]=note('note-holdbody-'+n)
      this.up[i]=note('receptor-up-'+n)
      this.down[i]=note('receptor-down-'+n)
    }
    const head=this.heads[0], receptor=this.up[0]
    this.noteHeight=this.laneWidth*(head?head.height/head.width:100/256)
    this.receptor=this.laneWidth*(receptor?receptor.height/receptor.width:277/256)
    const w=this.holder.clientWidth,h=this.holder.clientHeight
    const comboRight=s.hud.combo&&(s.rightHud==='both'||s.rightHud==='combo')
    const judgmentRight=s.judgments.enabled&&(s.rightHud==='both'||s.rightHud==='judgments')
    const onRight=comboRight||judgmentRight
    // Keep the lanes centered wherever they fit. In portrait and the small preview,
    // reserve space for feedback instead of drawing over the last lane.
    const showTotals=onRight&&!this.demo&&s.hud.totals&&w>700
    const left=showTotals?clamp(h*.163,117,240)+8:8
    const reserve=onRight?Math.min((w-left)*.38,h*.46):0
    const scale=Math.min(h*1920/1366/1080*s.scale/100,(w-left-reserve)/this.width)
    this.height=h/scale
    const dpr=Math.min(window.devicePixelRatio,1.5)
    this.canvas.style.width=Math.round(this.width*scale)+'px'
    this.canvas.style.height=h+'px'
    this.canvas.width=Math.round(this.width*scale*dpr)
    this.canvas.height=Math.round(h*dpr)
    this.ctx.setTransform(this.canvas.width/this.width,0,0,this.canvas.height/this.height,0,0)
    this.holder.style.setProperty('--stage-width',this.canvas.style.width)
    this.holder.style.setProperty('--hit-line',Math.round(this.receptor*scale)+'px')
    this.ctx.imageSmoothingEnabled=true
    this.lanes={ctx:this.ctx,w:this.width,h:this.height,atlas:new HudAtlas(this.canvas.width/this.width,s.judgments)}
    this.holder.classList.toggle('has-side',onRight)
    this.side=undefined
    this.combo=this.judgment=this.lanes
    if(onRight){
      const laneWidth=Math.round(this.width*scale)
      const center=Math.min(w/2,w-reserve-laneWidth/2)
      this.holder.style.setProperty('--lane-center',center+'px')
      const gap=w-center-laneWidth/2
      const gutter=Math.min(gap*(s.skin ? .15 : .075),h*(this.demo ? .012 : s.skin ? .095 : .027))
      const width=Math.round(gap-2*gutter)
      const side=this.holder.querySelector<HTMLCanvasElement>('.side-feedback')!
      side.style.width=width+'px'
      side.style.right=gutter+'px'
      side.width=Math.round(width*dpr)
      side.height=this.canvas.height
      // 48-unit digits fill about 14% of the screen height on a wide display.
      const unit=Math.min(h/340,width/129)
      const ctx=side.getContext('2d')!
      ctx.setTransform(unit*dpr,0,0,unit*dpr,0,0)
      this.side={ctx,w:side.width/(unit*dpr),h:side.height/(unit*dpr),atlas:new HudAtlas(unit*dpr,s.judgments,true)}
      if(comboRight)this.combo=this.side
      if(judgmentRight)this.judgment=this.side
    }
    this.mask=this.ctx.createLinearGradient(0,0,this.width,0)
    this.mask.addColorStop(0,'#0e1118');this.mask.addColorStop(.5,'#05070b');this.mask.addColorStop(1,'#0e1118')
    for(let i=0;i<this.count;i++){
      const x=i*this.laneWidth
      const body=this.ctx.createLinearGradient(x,0,x+this.laneWidth,0)
      const color=this.holdColors[i]
      body.addColorStop(0,color)
      body.addColorStop(.10,color+'80')
      body.addColorStop(.5,color+'de')
      body.addColorStop(.90,color+'80')
      body.addColorStop(1,color)
      this.bodies[i]=body
    }
  }
  hit(lane:number,j:Judgement,delta:number,time:number){
    this.feedback(j,time)
    this.flashes[lane]=time
    this.flashJ[lane]=j
    if(Number.isFinite(delta)&&j!==5){
      const ix=this.errorIndex++%64
      this.errors[ix]=delta;this.errorTimes[ix]=time
    }
  }
  feedback(j:Judgement,time:number){
    this.lastJudged=time
    this.judgement=j
  }
  start(time:number){this.playStart=time}
  laneAt(x:number){
    const bounds=this.canvas.getBoundingClientRect()
    return Math.floor((x-bounds.x)*this.count/bounds.width)
  }
  private receptorAt(i:number, lit:boolean) {
    const ctx=this.ctx, lane=this.laneWidth, x=lane*i, receptorY=this.height-this.receptor
    const sprite=lit?this.down[i]:this.up[i]
    if(sprite)ctx.drawImage(sprite,x,receptorY,lane,this.receptor)
    else{
      ctx.fillStyle=lit?this.laneColors[i]:'#262b34'
      ctx.fillRect(x+1,receptorY,lane-2,this.receptor)
      ctx.fillStyle=lit?'#fff':this.laneColors[i]
      ctx.fillRect(x+1,receptorY,lane-2,4)
      ctx.fillStyle=lit?'#0002':'#151820'
      ctx.fillRect(x+2,receptorY+7,lane-4,this.receptor-10)
      ctx.fillStyle=lit?'#fffa':'#393f4a'
      ctx.fillRect(x+5,receptorY+10,lane-10,2)
    }
  }
  // Submit receptor feedback during the input event, independent of the next scroll frame.
  press(lane:number,down:boolean) {
    const ctx=this.ctx
    ctx.save()
    if(this.settings.up){ctx.translate(0,this.height);ctx.scale(1,-1)}
    this.receptorAt(lane,down)
    ctx.restore()
  }
  draw(ms:number){
    const ctx=this.ctx, s=this.settings, play=this.play, w=this.width, h=this.height
    const receptorY=h-this.receptor, lane=this.laneWidth, note=this.noteHeight
    const pixels=s.speed[this.count]/(20*play.rate)
    const track=this.path.position(ms+s.visualOffset*play.rate)
    const low=track-(this.receptor+note)/pixels
    const high=track+(receptorY+note)/pixels
    ctx.save()
    if(s.up){ctx.translate(0,h);ctx.scale(1,-1)}
    ctx.fillStyle=this.mask!
    ctx.fillRect(0,0,w,h)
    if(this.background)ctx.drawImage(this.background,0,(h-Math.max(w*3,h))*.5,w,Math.max(w*3,h))
    if(s.lines){
      const bars=this.path.bars
      ctx.fillStyle='rgba(190,213,230,.31)'
      for(let i=lowerBound(bars,low);i<bars.length&&bars[i]<high;i++){
        const y=receptorY-(bars[i]-track)*pixels
        if(this.line)ctx.drawImage(this.line,0,y,w,2)
        else ctx.fillRect(0,y,w,1.5)
      }
    }
    const objects=this.path.objects
    for(let i=lowerBound(this.path.ends,low);i<objects.length;i++){
      const obj=objects[i]
      if(obj.low>high)break
      const n=obj.n
      if(n.state===HIT||obj.high<low)continue
      const l=n.lane,x=l*lane
      const head=n.state===HOLDING?receptorY:receptorY-(obj.head-track)*pixels
      const y=head-note
      if(n.state===MISSED)ctx.globalAlpha=.35
      if(n.end){
        const tail=receptorY-(obj.tail-track)*pixels
        const start=Math.min(tail,head)-note/2, length=Math.abs(head-tail)
        const body=this.body[l],end=this.tails[l]
        const alpha=ctx.globalAlpha
        ctx.globalAlpha=alpha*s.notes.brightness/100
        if(body)ctx.drawImage(body,x,start,lane,length)
        else{
          ctx.fillStyle=this.bodies[l]; ctx.fillRect(x+2,start,lane-4,length)
          ctx.fillStyle='#ffffff38';ctx.fillRect(x+lane*.22,start,lane*.56,length)
        }
        ctx.globalAlpha=alpha
        if(end)ctx.drawImage(end,x,tail-note,lane,note)
        else {ctx.fillStyle=this.holdColors[l];ctx.fillRect(x+1.6,tail-note,lane-3.2,note*.62)}
      }
      const sprite=n.end?this.lnHeads[l]:this.heads[l]
      if(sprite&&!n.mine)ctx.drawImage(sprite,x,y,lane,note)
      else{
        ctx.fillStyle=n.mine?'#ff5565':n.end?this.holdColors[l]:this.laneColors[l]
        ctx.fillRect(x+1.2,y+1,lane-2.4,note-2)
        ctx.fillStyle='rgba(0,22,55,.24)';ctx.fillRect(x+1.2,y+note-5,lane-2.4,4)
        ctx.fillStyle='rgba(255,255,255,.62)';ctx.fillRect(x+2,y+1,lane-4,2)
        if(n.mine){
          ctx.fillStyle='#351123'
          for(let k=1;k<5;k++)ctx.fillRect(x+lane*k/5-3,y+3,6,note-6)
        }
      }
      if(n.state===MISSED)ctx.globalAlpha=1
    }
    for(let i=0;i<this.count;i++){
      const x=lane*i
      const age=Math.max(0,(ms-this.flashes[i])/play.rate)
      this.receptorAt(i,!!play.pressed[i]||play.auto&&age<52)
      if(age<105&&this.flashJ[i]!==5){
        ctx.globalAlpha=(1-age/105)*.8
        ctx.fillStyle='#fff'
        ctx.fillRect(x,receptorY,lane,3)
        ctx.globalAlpha=1
      }
    }
    ctx.restore()
    this.hud(ms)
  }
  private hud(ms:number){
    const ctx=this.ctx, s=this.settings, w=this.width,c=w/2,h=this.height
    ctx.textAlign='center';ctx.textBaseline='middle'
    const age=Math.max(0,(ms-this.lastJudged)/this.play.rate)
    if(s.showKeys && ms<this.playStart+2500*this.play.rate){
      ctx.globalAlpha=clamp((2500-(ms-this.playStart)/this.play.rate)/500,0,1)
      ctx.font='600 23px Inter,sans-serif'
      ctx.fillStyle='white'
      for(let i=0;i<this.count;i++){
        const key=keyName(s.keys[this.count][i])
        ctx.fillText(key,(i+.5)*this.laneWidth,s.up?this.receptor+25:h-this.receptor-25,this.laneWidth-4)
      }
      ctx.globalAlpha=1
    }
    if(this.side)this.side.ctx.clearRect(0,0,this.side.w,this.side.h)
    if(this.play.score.combo&&s.hud.combo)this.drawCombo(age)
    if(s.hud.meter)this.meter(ms,c,h*s.hud.meterY/100)
    if(s.judgments.enabled&&s.judgments.visible[this.judgement]&&age<s.judgments.duration)this.drawJudgment(age)
    if(this.play.auto&&!this.demo){
      this.lanes.atlas.draw(ctx,this.lanes.atlas.autoplay,c,28)
    }
  }
  private drawCombo(age:number){
    const {ctx,w,h,atlas}=this.combo
    const right=this.combo===this.side
    const cy=right?clamp(h*this.settings.hud.comboY/100,30,h-42):h*this.settings.hud.comboY/100-5*pop(age,370)
    const str=String(this.play.score.combo)
    const pulse=right?1+.036*pop(age,500):1
    if(this.digits.length){
      const ratio=this.digits[0].width/this.digits[0].height
      const dh=Math.min(right?42*pulse:h*.075,w*.85/(str.length*ratio)),dw=dh*ratio
      for(let i=0;i<str.length;i++)ctx.drawImage(this.digits[+str[i]],w/2+dw*(i-str.length/2),cy-dh/2,dw,dh)
    }else{
      atlas.combo(ctx,str,w/2,cy,pulse)
    }
    if(right)atlas.draw(ctx,atlas.caption,w/2,cy+32)
  }
  private drawJudgment(age:number){
    const {ctx,w,h,atlas}=this.judgment
    const cfg=this.settings.judgments,j=this.judgement
    const right=this.judgment===this.side
    const progress=age/cfg.duration
    const bounce=cfg.motion==='pop'?pop(progress, .45):0
    const rise=cfg.motion==='rise'?(right?18:34)*progress:0
    const by=h*cfg.y/100-(right?2.5:5)*bounce-rise
    const scale=cfg.size/100*(1+(right ? .055 : .14)*bounce)
    ctx.globalAlpha=cfg.opacity/100*(cfg.motion==='still'?1:clamp((1-progress)/.4,0,1))
    const burst=this.bursts[j]
    if(burst){
      const ratio=burst.width/burst.height
      const height=Math.min((right?42:h*.13)*scale,w*.95/ratio),width=height*ratio
      const x=clamp(w*cfg.x/100-width/2,0,w-width)
      ctx.drawImage(burst,x,clamp(by-height/2,0,h-height),width,height)
    }else atlas.feedback(ctx,j,cfg.x,by,scale,w,h)
    ctx.globalAlpha=1
  }
  private meter(ms:number,c:number,y:number){
    const ctx=this.ctx
    ctx.fillStyle='#8997a077';ctx.fillRect(c-1,y-6,2,12)
    for(let i=this.errorIndex-1;i>=Math.max(0,this.errorIndex-64);i--){
      const k=i%64,t=(ms-this.errorTimes[k])/this.play.rate
      if(t>=1000)break
      ctx.globalAlpha=.85-t*.0008
      const x=c+this.errors[k]
      ctx.fillStyle=hitColor(this.errors[k]);ctx.fillRect(x-1.6,y-5,3.2,10)
      if(i===this.errorIndex-1){
        ctx.beginPath();ctx.moveTo(x-4,y-11);ctx.lineTo(x+4,y-11);ctx.lineTo(x,y-6);ctx.fill()
      }
    }
    ctx.globalAlpha=1
  }
}

type Glyph={sourceX:number,width:number,advance:number}

// Build the outlined HUD text at the field's backing resolution on resize.
// No per-frame font selection, measurement, outline creation or text layout.
class HudAtlas {
  private image=document.createElement('canvas')
  private ratio:number
  private digits:Glyph[]
  readonly judgements:Glyph[]
  readonly autoplay:Glyph
  private tracking:number
  readonly caption:Glyph
  constructor(ratio:number,style:JudgmentStyle,side=false){
    this.ratio=ratio
    this.tracking=side?-2:0
    const ctx=this.image.getContext('2d')!
    const paint:(()=>void)[]=[]
    let cursor=0
    const glyph=(text:string,face:string,color:string,spacing=0)=>{
      ctx.font=face
      ctx.letterSpacing=spacing+'px'
      const advance=ctx.measureText(text).width
      const width=Math.ceil((advance+24)*ratio)
      const sourceX=cursor
      cursor+=width
      paint.push(()=>{
        ctx.font=face;ctx.fillStyle=color;ctx.letterSpacing=spacing+'px'
        ctx.lineWidth=side?1.5:4
        const x=(sourceX+width/2)/ratio, y=this.image.height/(2*ratio)
        ctx.strokeText(text,x,y)
        ctx.fillText(text,x,y)
      })
      return {sourceX,width,advance}
    }
    this.digits=Array.from('0123456789',d=>glyph(d,side?'770 49px Inter,sans-serif':'800 48px '+font,'#fff'))
    this.caption=glyph('COMBO','680 10px Inter,sans-serif','#e0e6f0',1.8)
    const face={italic:'italic 900 '+(side?18:29)+'px '+font,bold:'800 '+(side?19:30)+'px '+font,compact:'700 '+(side?15:23)+'px Inter,sans-serif'}[style.face]
    this.judgements=style.labels.map((label,i)=>glyph(style.face==='italic'?label.toUpperCase():label,face,style.colors[i]))
    this.autoplay=glyph('AUTOPLAY','700 14px Inter,sans-serif','#fff')
    this.image.width=cursor
    this.image.height=Math.ceil(68*ratio)
    ctx.scale(ratio,ratio)
    ctx.textAlign='center';ctx.textBaseline='middle'
    ctx.lineJoin='round';ctx.strokeStyle='#000a'
    for(const draw of paint)draw()
  }
  draw(ctx:CanvasRenderingContext2D,g:Glyph,x:number,y:number){
    const r=this.ratio,h=this.image.height
    const left=Math.round(x*r-g.width/2)/r,top=Math.round(y*r-h/2)/r
    ctx.drawImage(this.image,g.sourceX,0,g.width,h,left,top,g.width/r,h/r)
  }
  feedback(ctx:CanvasRenderingContext2D,index:number,x:number,y:number,scale:number,w:number,h:number){
    const g=this.judgements[index]
    const width=Math.min(w,g.width*scale/this.ratio)
    const height=width*this.image.height/g.width
    const cy=clamp(y,.33*height,h-.33*height)
    ctx.drawImage(this.image,g.sourceX,0,g.width,this.image.height,clamp(w*x/100-width/2,0,w-width),cy-height/2,width,height)
  }
  combo(ctx:CanvasRenderingContext2D,text:string,x:number,y:number,pulse:number){
    const gap=this.tracking
    let width=gap*(text.length-1)
    for(let i=0;i<text.length;i++)width+=this.digits[+text[i]].advance
    const scale=Math.min(pulse,x*1.9/width)
    if(scale!==1){
      ctx.save()
      ctx.translate(x,y)
      ctx.scale(scale,scale)
      x=y=0
    }
    x-=width/2
    for(let i=0;i<text.length;i++){
      const d=this.digits[+text[i]]
      this.draw(ctx,d,x+d.advance/2,y)
      x+=d.advance+gap
    }
    if(scale!==1)ctx.restore()
  }
}
