// SPDX-License-Identifier: MPL-2.0
import type {Skin} from './skin.ts'
import type {Sample,Settings} from './types.ts'

export const instruments={click:'Click',wood:'Wood',snap:'Snap',bell:'Bell',kick:'Kick',soft:'Soft tap'}
type Instrument=keyof typeof instruments

// Generate short one-shots once, at the device's sample rate.
export function synthesize(kind:Instrument,sr:number){
  const duration={click:.032,wood:.08,snap:.085,bell:.26,kick:.14,soft:.06}[kind]
  const data=new Float32Array(Math.ceil(sr*duration))
  let seed=73,last=0
  for(let i=0;i<data.length;i++){
    const t=i/sr, phase=2*Math.PI*t
    let value=0
    switch(kind){
      case 'click':value=(.53*Math.sin(1380*phase)+.21*Math.sin(2470*phase))*Math.exp(-205*t);break
      case 'wood':value=(.68*Math.sin(660*phase)+.27*Math.sin(1610*phase))*Math.exp(-91*t);break
      case 'snap':{
        seed=seed*16807%2147483647
        const noise=seed/1073741824-1
        const strike=Math.exp(-145*t)+(t>.009?.55*Math.exp(-105*(t-.009)):0)
        value=.43*(noise-last)*strike+.17*Math.sin(1020*phase)*Math.exp(-95*t)
        last=noise
        break
      }
      case 'bell':value=.51*Math.sin(1175*phase)*Math.exp(-24*t)+.23*Math.sin(3160*phase)*Math.exp(-48*t);break
      case 'kick':value=.88*Math.sin(phase*99+11*(1-Math.exp(-180*t)))*Math.exp(-45*t);break
      case 'soft':value=.61*Math.sin(430*phase)*Math.exp(-115*t);break
    }
    data[i]=value*Math.min(1,(duration-t)*500)
  }
  return data
}

export function hitVoice(v:Settings['voices'],keys:number,lane:number,tail:boolean){
  const choice=v.lanes[keys][lane]
  if(tail&&v.release!=='match')return v.release
  return choice==='tap'?v.tap:choice
}

// Web Audio output and keyboard event timestamps share the page's performance
// timeline. Estimate their offset instead of accumulating frame deltas.
export class AudioClock {
  origin=0
  private offset=NaN
  private lastStamp=-1
  private frameAge=0
  rate=1
  sync(ctx:AudioContext){
    const stamp=ctx.getOutputTimestamp()
    if(!stamp.performanceTime||!stamp.contextTime||stamp.contextTime===this.lastStamp)return
    this.lastStamp=stamp.contextTime
    const observed=stamp.performanceTime-1000*stamp.contextTime
    if(!Number.isFinite(this.offset)||Math.abs(observed-this.offset)>40)this.offset=observed
    else this.offset+=(observed-this.offset)*.075
  }
  reset(ctx:AudioContext,origin:number,rate:number){
    this.origin=origin*1000
    this.rate=rate
    this.offset=performance.now()-ctx.currentTime*1000
    this.lastStamp=-1
    this.sync(ctx)
  }
  at(stamp:number){return (stamp-this.offset-this.origin)*this.rate}
  // rAF supplies a regular display timestamp even if the callback wakes up
  // late. Track its usual dispatch delay without turning a single late wakeup
  // into a jump in note travel. Input and scoring always use actual timestamps.
  visualAt(stamp:number,now:number){
    const error=now-stamp-this.frameAge
    this.frameAge+=Math.max(-.1,Math.min(.1,.05*error))
    return this.at(stamp+this.frameAge)
  }
}

export class Sound {
  readonly ctx=new AudioContext({latencyHint:'interactive'})
  private music=this.ctx.createGain()
  private sfx=this.ctx.createGain()
  private hits=this.ctx.createGain()
  private pitch=1
  private buffers=new Map<string,AudioBuffer>()
  samples:Sample[]=[]
  private source?:AudioBufferSourceNode
  private decoded?:AudioBuffer
  private asset?:Blob
  private decoding?:Promise<AudioBuffer>
  private skin:Skin
  readonly clock=new AudioClock()
  private settings:Settings
  constructor(settings:Settings,skin:Skin){
    this.settings=settings
    this.skin=skin
    this.music.connect(this.ctx.destination)
    this.sfx.connect(this.ctx.destination)
    this.hits.connect(this.sfx)
    this.volume(settings)
    const sr=this.ctx.sampleRate
    for(const kind of Object.keys(instruments) as Instrument[]){
      const data=synthesize(kind,sr)
      const buffer=this.ctx.createBuffer(1,data.length,sr)
      buffer.copyToChannel(data,0)
      this.buffers.set(kind,buffer)
    }
  }
  async decodeSample(file:File){
    const buffer=await this.ctx.decodeAudioData(await file.arrayBuffer())
    if(buffer.duration>5)throw new Error('Choose a hit sound up to 5 seconds long.')
    return buffer
  }
  addSample(sample:Sample,buffer:AudioBuffer){
    this.buffers.set(sample.id,buffer)
    this.samples.push(sample)
  }
  removeSample(id:string){
    this.samples=this.samples.filter(v=>v.id!==id)
    this.buffers.delete(id)
  }
  volume(s:Settings){
    this.music.gain.value=s.master*s.music/10000
    this.sfx.gain.value=s.master*s.sfx/10000
    this.hits.gain.value=s.voices.volume/100
    this.pitch=2**(s.voices.pitch/12)
  }
  get calibrationBus(){return this.music}
  async unlock(){if(this.ctx.state!=='running')await this.ctx.resume()}
  async load(blob:Blob){
    if(this.asset===blob)return this.decoding!
    this.asset=blob
    this.decoded=undefined
    this.decoding=blob.arrayBuffer().then(raw=>this.ctx.decodeAudioData(raw))
    try{
      const data=await this.decoding
      if(this.asset===blob)this.decoded=data
      return data
    }catch(error){if(this.asset===blob)this.asset=undefined;throw error}
  }
  get duration(){return (this.decoded?.duration??0)*1000}
  play(ms:number,rate:number){
    this.stop()
    if(!this.decoded)throw new Error('Audio is still loading.')
    const src=this.ctx.createBufferSource()
    src.buffer=this.decoded
    src.playbackRate.value=rate
    src.connect(this.music)
    const when=this.ctx.currentTime+.015+Math.max(0,-ms)/1000/rate
    const start=Math.min(this.decoded.duration,Math.max(0,ms/1000))
    this.clock.reset(this.ctx,when-start/rate,rate)
    src.start(when,start)
    this.source=src
  }
  time(){
    this.clock.sync(this.ctx)
    return this.clock.at(performance.now())
  }
  stop(){
    if(!this.source)return
    this.source.stop()
    this.source.disconnect()
    this.source=undefined
  }
  strike(keys:number,lane:number,tail:boolean){
    if(this.settings.hits)this.playVoice(hitVoice(this.settings.voices,keys,lane,tail))
  }
  playVoice(id:string){
    if(id==='off'||this.sfx.gain.value===0||this.hits.gain.value===0)return
    const buffer=id==='default'?this.skin.effects.get('hit')??this.buffers.get('click'):this.buffers.get(id)
    if(!buffer)throw new Error('Unknown hit sound: '+id)
    this.oneShot(buffer,this.hits,this.pitch)
  }
  hit(effect:'combobreak'|'failure'|'retry'){
    const buffer=this.skin.effects.get(effect)
    if(buffer&&this.sfx.gain.value)this.oneShot(buffer,this.sfx,1)
  }
  private oneShot(buffer:AudioBuffer,bus:GainNode,rate:number){
    const src=this.ctx.createBufferSource()
    src.buffer=buffer
    src.playbackRate.value=rate
    src.connect(bus)
    src.start()
  }
}
