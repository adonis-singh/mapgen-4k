// SPDX-License-Identifier: MPL-2.0
import {clamp} from './types.ts'
import type {Sound} from './audio.ts'
export interface Measurement {
  hz:number
  outputMs:number
  leadMs:number
  hitCorrection:number
  disabledHits:boolean
}
export function median(values:number[]){
  const sorted=values.slice().sort((a,b)=>a-b)
  const half=sorted.length>>1
  return sorted.length%2?sorted[half]:(sorted[half-1]+sorted[half])/2
}
export function displayTiming(intervals:number[],frameAges:number[],pipeline:number[]){
  const period=median(intervals)
  const leadMs=Math.round(clamp(period-median(frameAges),0,period))
  return {hz:Math.round(1000/period),leadMs,outputMs:Math.round(Math.max(0,median(pipeline)))}
}

// The output clock already includes the audio buffer and device delay. The
// visual estimate is only the remaining time until the next display refresh.
export async function measure(sound:Sound,signal:AbortSignal){
  await sound.unlock()
  signal.throwIfAborted()
  const ctx=sound.ctx
  const silent=ctx.createBufferSource()
  silent.buffer=ctx.createBuffer(1,ctx.sampleRate*3,ctx.sampleRate)
  silent.connect(ctx.destination)
  silent.start()
  const times:number[]=[],ages:number[]=[],pipeline:number[]=[]
  return new Promise<ReturnType<typeof displayTiming>>((resolve,reject)=>{
    let request=0,last=0
    const start=performance.now()
    const cleanup=()=>{
      cancelAnimationFrame(request)
      silent.stop();silent.disconnect()
      signal.removeEventListener('abort',cancel)
    }
    const cancel=()=>{cleanup();reject(signal.reason)}
    signal.addEventListener('abort',cancel,{once:true})
    function frame(stamp:number){
      const now=performance.now()
      const elapsed=now-start
      if(elapsed>350&&last>0&&stamp>last){
        const {performanceTime,contextTime}=ctx.getOutputTimestamp()
        if(performanceTime && contextTime){
          pipeline.push(1000*(ctx.currentTime-contextTime)-(now-performanceTime))
        }
        times.push(stamp-last)
        ages.push(now-stamp)
      }
      last=stamp
      if(elapsed<2150){request=requestAnimationFrame(frame);return}
      cleanup()
      if(times.length<24||pipeline.length<24||document.hidden){
        reject(new Error('Keep this tab visible and try again.'));return
      }
      resolve(displayTiming(times,ages,pipeline))
    }
    request=requestAnimationFrame(frame)
  })
}
export function tapResult(errors:number[]){
  if(errors.length<6)throw new Error('Try again and tap along with at least six beats.')
  const delay=median(errors)
  const deviation=median(errors.map(e=>Math.abs(e-delay)))
  if(deviation>35)throw new Error('The taps were uneven. Try again with a steady beat.')
  return Math.round(delay)
}
export async function tapCalibration(sound:Sound,signal:AbortSignal,progress:(n:number)=>void){
  await sound.unlock()
  signal.throwIfAborted()
  const ctx=sound.ctx
  const origin=ctx.currentTime+.35
  const beat=.5, pulses=12
  const buffer=ctx.createBuffer(1,ctx.sampleRate*beat*pulses,ctx.sampleRate)
  const data=buffer.getChannelData(0)
  for(let i=0;i<pulses;i++){
    const start=Math.round(i*beat*ctx.sampleRate)
    for(let n=0;n<ctx.sampleRate*.065;n++){
      const t=n/ctx.sampleRate
      data[start+n]=.75*Math.sin(t*2*Math.PI*960)*Math.exp(-95*t)
    }
  }
  const src=ctx.createBufferSource()
  src.buffer=buffer
  src.connect(sound.calibrationBus)
  const taps=new Map<number,number>()
  return new Promise<number>((resolve,reject)=>{
    function key(e:KeyboardEvent){
      if(e.code==='Escape')return
      if(!['Space','KeyA','KeyS','KeyK','KeyL','KeyD','KeyF','KeyJ'].includes(e.code))return
      e.preventDefault();e.stopImmediatePropagation()
      if(e.repeat)return
      const {performanceTime,contextTime}=ctx.getOutputTimestamp()
      if(!performanceTime||!contextTime)return
      const at=(contextTime-origin)*1000+e.timeStamp-performanceTime
      const n=Math.round(at/(beat*1000))
      const delta=at-n*beat*1000
      if(n<2||n>=pulses||Math.abs(delta)>180||taps.has(n))return
      taps.set(n,delta)
      progress(taps.size)
    }
    const clear=()=>{
      src.disconnect()
      window.clearTimeout(timer)
      signal.removeEventListener('abort',cancel)
      window.removeEventListener('keydown',key,true)
    }
    const cancel=()=>{src.stop();clear();reject(signal.reason)}
    const timer=window.setTimeout(()=>{
      clear()
      try{resolve(tapResult([...taps.values()]))}catch(e){reject(e)}
    },(origin-ctx.currentTime+beat*pulses+ctx.outputLatency+.2)*1000)
    signal.addEventListener('abort',cancel,{once:true})
    window.addEventListener('keydown',key,true)
    src.start(origin)
  })
}
