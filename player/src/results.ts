// SPDX-License-Identifier: MPL-2.0
import {$,node,rateText} from './dom.ts'
import {clamp,names,grade,displayScore,type Result,type Song} from './types.ts'
import {settings} from './store.ts'

export function scoreRow(result:Result,select:()=>void){
  const r=node('button','record')
  const score=node('div'),accuracy=node('span')
  score.append(node('strong','',displayScore(result.score)),node('small','',new Date(result.date).toLocaleDateString()+' · '+rateText(result.rate)))
  accuracy.append(node('strong','',result.accuracy.toFixed(2)+'%'),node('small','',result.combo+'×'))
  r.append(node('b','',result.failed?'F':grade(result.accuracy)),score,accuracy)
  r.onclick=select
  return r
}
export function displayResults(result:Result,song:Song){
  const {colors}=settings.judgments
  const level=song.levels[result.index]
  $('resultTitle').textContent=song.title
  $('resultArtist').textContent=song.artist+' · '+level.name+' · by '+level.creator
  $('resultMode').textContent=[level.keys+'K',rateText(result.rate),result.mirror?'Mirror':'',result.noFail?'No Fail':'',result.auto?'Autoplay':''].filter(Boolean).join('  ·  ')
  const failed=result.failed
  $('resultGrade').textContent=failed?'F':grade(result.accuracy)
  $('resultGrade').style.color=failed?'#ff8192':result.accuracy>=95?'#ffde7c':'#51c5f9'
  $('resultState').textContent=failed?'Failed at '+Math.floor(100*result.progress)+'%':result.auto?'Autoplay':result.counts[5]?'Cleared':'Full Combo'
  const stat=(label:string,value:string,color='')=>{
    const col=node('div')
    const name=node('span','',label)
    name.style.color=color
    col.append(name,node('b','',value))
    return col
  }
  $('resultStats').replaceChildren(stat('Score',displayScore(result.score)),stat('Accuracy',result.accuracy.toFixed(2)+'%'),stat('Max Combo',result.combo+'×'))
  $('resultJudgements').replaceChildren(...names.map((n,i)=>stat(n,String(result.counts[i]),colors[i])))
  const values=result.errors.filter((value,i)=>Number.isFinite(value)&&result.judgments[i]!==5)
  const mean=values.reduce((sum,v)=>sum+v,0)/Math.max(1,values.length)
  const sd=Math.sqrt(values.reduce((sum,v)=>sum+(v-mean)**2,0)/Math.max(1,values.length))
  $('resultTiming').textContent=values.length?`${Math.abs(mean).toFixed(1)} ms ${mean<0?'early':'late'}  ·  σ ${sd.toFixed(1)} ms`:'No timed hits'
  const canvas=$<HTMLCanvasElement>('timingPlot')
  const w=canvas.width=canvas.clientWidth*2,h=canvas.height=canvas.clientHeight*2
  const ctx=canvas.getContext('2d')!
  ctx.fillStyle='#111623eb';ctx.fillRect(0,0,w,h)
  ctx.font='500 22px Inter';ctx.fillStyle='#9babc0';ctx.fillText('Late',20,35);ctx.fillText('Early',20,h-18)
  ctx.fillStyle='#fff4';ctx.fillRect(0,h/2,w,1)
  ctx.fillStyle='#51c5f910';ctx.fillRect(0,h/2-.06*h,w,.12*h)
  for(let i=0;i<result.times.length;i++){
    const j=result.judgments[i],x=clamp(result.times[i]/level.duration,0,1)*w
    ctx.fillStyle=colors[j]
    ctx.globalAlpha=.78
    if(j===5||!Number.isFinite(result.errors[i])){ctx.fillRect(x-1.6,0,3.2,12);continue}
    const y=h/2-clamp(result.errors[i]/200,-1,1)*h*.47
    ctx.fillRect(x-2,y-2,4,4)
  }
  ctx.globalAlpha=1
}
