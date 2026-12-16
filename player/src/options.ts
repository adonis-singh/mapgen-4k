// SPDX-License-Identifier: MPL-2.0
import {settings as s,saveSettings,library,downloadPack} from './store.ts'
import {$,node,icon,rateText,tell} from './dom.ts'
import {defaults,keyName,defaultLanes,names,formats,type Pack,type Format} from './types.ts'
import {instruments,hitVoice,type Sound} from './audio.ts'
import {measure,tapCalibration} from './calibrate.ts'
import type {Skin} from './skin.ts'

import {Preview} from './preview.ts'

const root=$('content')
let controls:HTMLElement=root
let preview:Preview|undefined
export const panel=$<HTMLDialogElement>('panel')
let binding=-1,mode=4
let run:AbortController|undefined
function dispose(){
  run?.abort()
  preview?.destroy()
  preview=undefined
  binding=-1
}
panel.addEventListener('close',dispose)
function add(tag:'h3'|'p'|'small',text:string){controls.append(node(tag,'',text))}
function row(label:string,control:HTMLElement){
  const box=node('label','row')
  box.append(node('span','',label),control)
  controls.append(box)
  return box
}
function buttons(...labels:[string,string,string?][]){
  const actions=node('div','actions')
  for(const [text,action,style] of labels){
    const button=node('button',style??'',text)
    button.dataset.action=action
    actions.append(button)
  }
  controls.append(actions)
}
function slider(label:string,value:number,lo:number,hi:number,step:number,unit:string,update:(value:number)=>void){
  const range=node('input')
  range.type='range';range.min=String(lo);range.max=String(hi);range.step=String(step)
  range.value=String(value)
  range.setAttribute('aria-label',label)
  const out=node('output')
  const refresh=()=>out.textContent=(unit==='x'?rateText(+range.value):Number(range.value).toFixed(step>=1?0:1)+unit)
  const box=row(label,range);box.append(out)
  refresh()
  range.oninput=()=>{update(+range.value);refresh();saveSettings();preview?.flash()}
  return (v:number)=>{range.value=String(v);refresh()}
}
function check(label:string,value:boolean,update:(v:boolean)=>void){
  const input=node('input')
  input.type='checkbox';input.checked=value;input.setAttribute('aria-label',label)
  input.onchange=()=>{update(input.checked);saveSettings();preview?.flash()}
  row(label,input)
  return input
}
export function begin(title:string){
  dispose()
  panel.classList.remove('settings')
  controls=root
  $('panelTitle').textContent=title
  controls.replaceChildren()
  if(!panel.open)panel.showModal()
  panel.scrollTop=0
}
export function showExport(pack:Pack){
  begin('Export mapset')
  const title=node('p','export-title',pack.song.title)
  const list=node('div','export-list')
  const status=node('small','export-message')
  status.setAttribute('role','status')
  for(const id of Object.keys(formats) as Format[]){
    const b=node('button','export-format')
    b.dataset.format=id
    b.append(icon('Download'),node('strong','',formats[id]),node('span','',id==='sm'?'.sm + audio (.zip)':'.'+id))
    b.onclick=async()=>{
      list.inert=true
      status.textContent='Exporting…'
      try{
        await downloadPack(pack,id)
        if(list.isConnected)panel.close()
      }catch(error){status.textContent=error instanceof Error?error.message:String(error)}
      finally{list.inert=false}
    }
    list.append(b)
  }
  controls.append(title,list,status)
}
function keyButtons(){
  const keys=controls.querySelector('.bindings')!
  keys.replaceChildren(...s.keys[mode].map((code,index)=>{
    const b=node('button',binding===index?'listen':'',binding===index?'…':keyName(code))
    b.title='Lane '+(index+1);b.setAttribute('aria-label','Bind lane '+(index+1))
    b.onclick=()=>{binding=index;keyButtons()}
    return b
  }))
}
export function rebind(event:KeyboardEvent){
  if(!panel.open||binding===-1)return false
  event.preventDefault()
  const code=event.code
  if(code==='Escape'){binding=-1;keyButtons();return true}
  if(!code||event.ctrlKey||event.metaKey||event.altKey||['Backquote','F3','F4','F11','Tab'].includes(code))return true
  const duplicate=s.keys[mode].indexOf(code)
  if(duplicate!==-1)s.keys[mode][duplicate]=s.keys[mode][binding]
  s.keys[mode][binding]=code
  saveSettings()
  binding=-1;keyButtons();preview?.refresh()
  return true
}

type Choice=[string,string]
function picker<T extends string>(label:string,options:readonly (readonly [T,string])[],selected:T,change:(v:T)=>void){
  const input=node('select')
  input.setAttribute('aria-label',label)
  for(const [id,title] of options)input.add(new Option(title,id))
  input.value=selected
  input.onchange=()=>{change(input.value as T);saveSettings();preview?.flash()}
  return input
}
function colorControl(label:string,value:string,set:(v:string)=>void,hex=true){
  const box=node('label','swatch')
  const input=node('input')
  input.type='color';input.value=value
  input.setAttribute('aria-label',label)
  const code=node('span','hex',value.toUpperCase())
  input.oninput=()=>{
    code.textContent=input.value.toUpperCase()
    set(input.value);saveSettings();preview?.refresh()
  }
  box.append(input)
  if(hex)box.append(code)
  return box
}
function section(name:string){
  const heading=node('h3','setting-group',name)
  controls.append(heading)
  return heading
}

function playfield(){
  section(mode+'K controls')
  controls.append(node('div','bindings'));keyButtons()
  section('Scroll')
  slider('Scroll speed',s.speed[mode],5,100,.1,'',v=>s.speed[mode]=v)
  slider('Playfield scale',s.scale,50,120,1,'%',v=>{s.scale=v;preview?.refresh()})
  slider('Background dim',s.dim,0,100,1,'%',v=>{s.dim=v;preview?.refresh()})
  check('Upscroll',s.up,v=>s.up=v)
  check('Timing lines',s.lines,v=>s.lines=v)
  check('Show lane keys at start',s.showKeys,v=>s.showKeys=v)
}
function notePanel(skin:Skin,repaint:()=>void){
  const palette=s.notes.palettes[mode]
  if(skin.images.has(mode+'/note-hitobject-1')){
    check('Use imported note textures',s.notes.useSkin,v=>{s.notes.useSkin=v;repaint()})
    if(s.notes.useSkin){
      add('small','Turn off imported textures to use custom lane colors.')
      return
    }
  }
  const presets:[string,string[]][]=[
    ['Mapgen',defaultLanes(mode)],
    ['Frost',['#68e3ff','#aaaaff','#aaaaff','#68e3ff']],
    ['Sunset',['#ff8585','#ffcf69','#ffcf69','#ff8585']],
    ['Spectrum',['#54e0bb','#62bdff','#bb9bff','#ff7ba0','#ffc75e']],
    ['Mono',['#f5f7ff']]
  ]
  section('Palettes')
  const themes=node('div','palettes')
  for(const [name,colors] of presets){
    const tones=Array.from({length:mode},(_,i)=>colors[i%colors.length])
    const b=node('button','palette')
    const strip=node('div','strip')
    for(const color of tones){
      const chip=node('i');chip.style.background=color;strip.append(chip)
    }
    b.setAttribute('aria-pressed',String(tones.every((c,i)=>palette.tap[i]===c)))
    b.append(strip,node('span','',name))
    b.onclick=()=>{palette.tap=tones;saveSettings();repaint()}
    themes.append(b)
  }
  controls.append(themes)
  section('Notes and holds')
  check('Match holds to taps',palette.linked,v=>{
    if(!v)palette.hold=[...palette.tap]
    palette.linked=v;repaint()
  })
  slider('Hold body brightness',s.notes.brightness,10,100,1,'%',v=>s.notes.brightness=v)
  const table=node('div','lane-table')
  table.classList.toggle('linked',palette.linked)
  table.append(node('span','','Lane'),node('span','',palette.linked?'Note color':'Tap'))
  if(!palette.linked)table.append(node('span','','Hold'))
  for(let i=0;i<mode;i++){
    const label=node('span','lane-name')
    label.append(node('kbd','',keyName(s.keys[mode][i])),node('span','','Lane '+(i+1)))
    table.append(label,colorControl('Lane '+(i+1)+' tap color',palette.tap[i],v=>{
      palette.tap[i]=v
      themes.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed','false'))
    }))
    if(!palette.linked)table.append(colorControl('Lane '+(i+1)+' hold color',palette.hold[i],v=>palette.hold[i]=v))
  }
  controls.append(table)
}
function rightHud(repaint:()=>void){
  const label='Right of lanes'
  row(label,picker(label,[
    ['none','None'],['both','Combo + judgments'],['combo','Combo only'],['judgments','Judgments only']
  ] as const,s.rightHud,v=>{s.rightHud=v;repaint()}))
}
function judgmentPanel(skin:Skin,repaint:()=>void){
  const j=s.judgments
  check('Show judgments',j.enabled,v=>{j.enabled=v;repaint()})
  if(!j.enabled)return
  const sprites=Array.from(skin.images.keys()).some(id=>id.startsWith('shared/judge-'))
  if(sprites)check('Use imported judgments',j.useSkin,v=>{j.useSkin=v;repaint()})
  section('Placement')
  rightHud(repaint)
  const x=slider('Horizontal',j.x,0,100,1,'%',v=>j.x=v)
  const y=slider('Vertical',j.y,4,96,1,'%',v=>j.y=v)
  preview?.position((a,b)=>{j.x=a;j.y=b;x(a);y(b)})
  slider('Size',j.size,50,180,1,'%',v=>j.size=v)
  slider('Opacity',j.opacity,10,100,1,'%',v=>j.opacity=v)
  section('Appearance')
  row('Animation',picker('Animation',[['pop','Pop'],['rise','Float up'],['fade','Fade'],['still','None']] as const,j.motion,v=>j.motion=v))
  slider('Duration',j.duration,100,1200,10,' ms',v=>j.duration=v)
  const useImages=sprites&&j.useSkin
  if(!useImages)row('Text style',picker('Text style',[['italic','Italic caps'],['bold','Bold'],['compact','Compact']] as const,j.face,v=>{j.face=v;preview?.refresh()}))
  section('Labels and colors')
  if(useImages)add('small','Skin art replaces custom text. Colors still apply to the counters and results.')
  names.forEach((name,i)=>{
    const line=node('div','judgment-setting')
    const visible=node('input')
    visible.type='checkbox';visible.checked=j.visible[i];visible.setAttribute('aria-label','Show '+name)
    visible.onchange=()=>{j.visible[i]=visible.checked;preview?.flash(i);saveSettings()}
    const demo=node('button','grade-test',name)
    demo.onclick=()=>preview?.flash(i)
    demo.title='Preview '+name
    line.append(visible,demo)
    if(!useImages){
      const text=node('input','judge-name')
      text.type='text';text.maxLength=18;text.value=j.labels[i];text.placeholder=name
      text.setAttribute('aria-label',name+' label')
      text.oninput=()=>{j.labels[i]=text.value.trim()||name;saveSettings();preview?.flash(i);preview?.refresh()}
      text.onblur=()=>text.value=j.labels[i]
      line.append(text)
    }
    line.append(colorControl(name+' color',j.colors[i],v=>{j.colors[i]=v;preview?.flash(i)},false))
    controls.append(line)
  })
}
function hudPanel(repaint:()=>void){
  section('Placement')
  rightHud(repaint)
  check('Show combo',s.hud.combo,v=>{s.hud.combo=v;repaint()})
  slider('Combo position',s.hud.comboY,5,95,1,'%',v=>s.hud.comboY=v)
  slider('Judgment position',s.judgments.y,4,96,1,'%',v=>s.judgments.y=v)
  section('Playfield')
  check('Timing meter',s.hud.meter,v=>s.hud.meter=v)
  slider('Meter position',s.hud.meterY,4,96,1,'%',v=>s.hud.meterY=v)
  section('Screen')
  check('Judgment counters',s.hud.totals,v=>s.hud.totals=v)
  check('Hit bubbles',s.bubbles,v=>s.bubbles=v)
  check('FPS counter',s.fps,v=>s.fps=v)
}


function hitPanel(sound:Sound,skin:Skin,repaint:()=>void){
  const v=s.voices
  const files=sound.samples.map(({id,file}):Choice=>[id,file.name])
  const voices:Choice[]=[
    ['default',skin.effects.has('hit')?'Skin hit':'Click'],
    ...Object.entries(instruments).filter(([id])=>id!=='click'||skin.effects.has('hit')) as Choice[],
    ...files
  ]
  const listen=async(id:string)=>{
    await sound.unlock()
    sound.playVoice(id)
  }
  const assignment=(label:string,choices:Choice[],id:string,update:(value:string)=>void,resolve:()=>string)=>{
    const selector=picker(label,choices,id,value=>{
      update(value)
      void listen(resolve()).catch(tell)
    })
    const group=node('div','voice-choice')
    const play=node('button','test-voice')
    play.title='Listen to '+label.toLowerCase()
    play.setAttribute('aria-label',play.title)
    play.append(icon('Play'))
    play.onclick=()=>void listen(resolve()).catch(tell)
    group.append(selector,play)
    const line=node('div','row')
    line.append(node('span','',label),group)
    controls.append(line)
    return play
  }
  check('Hit sounds',s.hits,value=>{s.hits=value;repaint()})
  if(!s.hits)add('small','Muted during play.')
  if(!s.master||!s.sfx||!v.volume)add('small','Check Master, Effects and Hit volume to hear previews.')
  section('Sounds')
  assignment('Tap',voices,v.tap,value=>v.tap=value,()=>v.tap)
  const release=assignment('Hold release',[['off','Off'],['match','Match lane'],...voices],v.release,
    value=>{v.release=value;release.disabled=value==='off'},()=>hitVoice(v,mode,0,true))
  release.disabled=v.release==='off'
  slider('Hit volume',v.volume,0,100,1,'%',value=>{v.volume=value;sound.volume(s)})
  slider('Pitch',v.pitch,-12,12,1,' st',value=>{v.pitch=value;sound.volume(s)})
  const status=node('small','sample-status')
  status.setAttribute('role','status')
  const upload=node('button','import-sample','Import sound')
  upload.prepend(icon('Upload'))
  const file=node('input')
  file.type='file';file.hidden=true;file.accept='audio/*'
  upload.onclick=()=>file.click()
  file.onchange=async()=>{
    const chosen=file.files?.[0]
    if(!chosen)return
    file.value=''
    upload.disabled=true
    try{
      const data=await sound.decodeSample(chosen)
      const sample={id:crypto.randomUUID(),file:chosen}
      await library.saveSamples([...sound.samples,sample])
      sound.addSample(sample,data)
      v.tap=sample.id
      saveSettings()
      if(upload.isConnected){
        repaint()
        await listen(sample.id)
      }
    }catch(error){
      status.textContent=error instanceof Error?error.message:String(error)
    }finally{upload.disabled=false}
  }
  const foot=node('div','file-row')
  foot.append(upload,file,node('small','','5 seconds max'))
  controls.append(foot,status)
  for(const sample of sound.samples){
    const button=node('button','delete-sample')
    button.append(icon('Trash2'))
    button.title='Remove '+sample.file.name
    button.setAttribute('aria-label',button.title)
    button.onclick=async()=>{
      if(!confirm('Remove '+sample.file.name+' from this browser?'))return
      button.disabled=true
      try{
        await library.saveSamples(sound.samples.filter(a=>a.id!==sample.id))
        sound.removeSample(sample.id)
        if(v.tap===sample.id)v.tap='default'
        if(v.release===sample.id)v.release='off'
        for(const lanes of Object.values(v.lanes))lanes.forEach((id,i)=>{if(id===sample.id)lanes[i]='tap'})
        saveSettings()
        if(button.isConnected)repaint()
      }catch(error){status.textContent=String(error);button.disabled=false}
    }
    const item=node('div','row saved-sample')
    item.append(node('span','',sample.file.name),button);controls.append(item)
  }
  section(mode+'K lane sounds')
  v.lanes[mode].forEach((current,i)=>{
    const lane='Lane '+(i+1)+' · '+keyName(s.keys[mode][i])
    assignment(lane,[['tap','Use tap'],['off','Off'],...voices],current,value=>v.lanes[mode][i]=value,()=>hitVoice(v,mode,i,false))
  })
}
function timingPanel(sound:Sound,mapId:string|undefined,stopPreview:()=>void){
  bindOptimiser(sound,stopPreview)
  section('Mixer')
  slider('Master volume',s.master,0,100,1,'%',v=>{s.master=v;sound.volume(s)})
  slider('Music',s.music,0,100,1,'%',v=>{s.music=v;sound.volume(s)})
  slider('Effects',s.sfx,0,100,1,'%',v=>{s.sfx=v;sound.volume(s)})
  section('Offsets')
  slider('Global audio offset',s.globalOffset,-300,300,1,' ms',v=>s.globalOffset=v)
  if(mapId)slider('Map offset',s.mapOffsets[mapId]??0,-400,400,1,' ms',v=>s.mapOffsets[mapId]=v)
  slider('Visual offset',s.visualOffset,-300,300,1,' ms',v=>s.visualOffset=v)
  add('small','Positive global offsets move the hit window earlier. Positive map offsets move it later. Visual offset changes only the notes you see.')
  const delay=Math.round(sound.ctx.outputLatency*1000)
  if(delay>0)add('small','Reported audio output latency · '+delay+' ms')
}
const sections=[
  ['play','Playfield','Keyboard'],['notes','Note colors','Palette'],['judge','Judgments','MessageSquare'],
  ['hud','HUD','LayoutDashboard'],['hits','Hit sounds','AudioLines'],['sound','Audio & timing','Volume2'],['skin','Skins','Paintbrush']
] as const
type Section=typeof sections[number][0]

function settingsPanel(first:Section,sound:Sound,keys:number,mapId:string|undefined,skin:Skin,stopPreview:()=>void){
  begin('Settings')
  mode=keys
  panel.classList.add('settings')
  const nav=node('nav','settings-nav')
  nav.setAttribute('aria-label','Settings categories')
  controls=node('div','settings-body')
  const footer=node('div','settings-foot')
  const tabs=new Map<Section,HTMLButtonElement>()
  const about=node('button','quiet','About Mapgen')
  about.dataset.action='about'
  const restore=node('button','quiet','Reset all')
  restore.dataset.action='reset'
  const resetTab=node('button','reset-section','Reset section')
  resetTab.prepend(icon('RotateCcw'))
  const done=node('button','primary','Done')
  done.dataset.action='close'
  footer.append(about,node('div','grow'),restore,resetTab,done)
  root.append(nav,controls,footer)
  const demo=preview=new Preview(mode,skin,root)
  let current=first
  const render=(section:Section,retain=false)=>{
    binding=-1
    run?.abort()
    current=section
    const scroll=retain?controls.scrollTop:0
    tabs.forEach((button,id)=>button.setAttribute('aria-pressed',String(section===id)))
    demo.position()
    controls.replaceChildren()
    const heading=node('div','settings-heading')
    heading.append(node('h2','',tabs.get(section)!.innerText))
    if(section==='play'||section==='notes'||section==='hits'){
      const modes=Object.keys(s.keys).map((count):Choice=>[count,count+'K'])
      const input=picker('Key mode',modes,String(mode),v=>{mode=Number(v);demo.changeMode(mode);render(current)})
      heading.append(input)
    }
    controls.append(heading)
    const repaint=()=>render(section,true)
    resetTab.hidden=section==='skin'
    switch(section){
      case 'play':playfield();break
      case 'notes':notePanel(skin,repaint);break
      case 'judge':judgmentPanel(skin,repaint);break
      case 'hits':hitPanel(sound,skin,repaint);break
      case 'hud':hudPanel(repaint);break
      case 'sound':timingPanel(sound,mapId,stopPreview);break
      case 'skin':skinPanel(skin,sound,repaint);break
    }
    controls.scrollTop=scroll
    demo.animate(true)
  }
  for(const [id,title,symbol] of sections){
    const item=node('button','settings-tab')
    item.append(icon(symbol),node('span','',title))
    item.onclick=()=>{render(id);item.scrollIntoView({block:'nearest',inline:'nearest'})}
    tabs.set(id,item);nav.append(item)
  }
  resetTab.onclick=()=>{
    switch(current){
      case 'play':
        s.keys[mode]=[...defaults.keys[mode]];s.speed[mode]=defaults.speed[mode]
        for(const k of ['up','lines','showKeys','scale','dim'] as const)Object.assign(s,{[k]:defaults[k]})
        break
      case 'notes':
        s.notes.palettes[mode]=structuredClone(defaults.notes.palettes[mode])
        s.notes.brightness=defaults.notes.brightness;s.notes.useSkin=true
        break
      case 'judge':s.judgments=structuredClone(defaults.judgments);break
      case 'hits':s.voices=structuredClone(defaults.voices);s.hits=true;break
      case 'hud':
        s.hud=structuredClone(defaults.hud);s.bubbles=defaults.bubbles;s.fps=defaults.fps
        s.rightHud=defaults.rightHud;s.judgments.y=defaults.judgments.y
        break
      case 'sound':
        previous=undefined;s.tuned=null;s.globalOffset=s.visualOffset=0
        if(mapId)delete s.mapOffsets[mapId]
        s.music=defaults.music;s.master=defaults.master;s.sfx=defaults.sfx
        break
    }
    sound.volume(s);saveSettings();render(current)
  }
  render(first)
  tabs.get(first)!.scrollIntoView({block:'nearest',inline:'nearest'})
}

function skinPanel(skin:Skin,sound:Sound,repaint:()=>void){
  section(s.skin?'Bar · Imported':'Mapgen · Built in')
  if(skin.available){
    const use=node('input')
    use.type='checkbox';use.checked=s.skin
    row('Use imported skin',use)
    use.onchange=async()=>{
      use.disabled=true
      try{
        if(use.checked)await skin.load(await library.skin(),sound.ctx)
        else skin.clear()
        s.skin=use.checked;saveSettings()
        if(use.isConnected)repaint()
        else preview?.refresh()
      }catch(error){use.checked=s.skin;tell(error)}
      finally{use.disabled=false}
    }
  }
  buttons(['Choose skin ZIP','pickSkin','primary'])
}

export function showOptions(kind:string,sound:Sound,keys:number,mapId:string|undefined,skin:Skin,stopPreview:()=>void){
  if(kind==='remove'){
    begin('Remove this mapset?')
    add('p','Your scores and original file are kept.')
    buttons(['Cancel','close'],['Remove','confirmRemove','danger'])
  } else if(kind==='mods'){
    begin('Modifiers')
    add('h3','Rate')
    slider('Playback speed',s.rate,.5,2,.05,'x',v=>s.rate=v)
    add('h3','Gameplay')
    check('Mirror the lanes',s.mirror,v=>s.mirror=v)
    check('No Fail',s.noFail,v=>s.noFail=v)
    check('Autoplay',s.auto,v=>s.auto=v)
    add('small','Autoplay scores aren’t saved.')
    buttons(['Reset modifiers','resetMods','link'],['Done','close','primary'])
  } else if(kind==='about'){
    begin('About Mapgen')
    add('p','Adapted from Quaver under MPL 2.0.')
    const links=[['GitHub','https://github.com/adonis-singh/mapgen-4k'],['Model on Hugging Face','https://huggingface.co/xdLawless/mapgen'],['Player source (ZIP)','source.zip'],['MPL 2.0','source/LICENSE'],['Third-party licenses','licenses.txt']]
    if(STATIC_DEMO||VIDEO_LINKS||HOSTED)links.push(['Music credits','demo.txt'])
    for(const [text,href] of links){
      const a=node('a','',text)
      a.href=href;a.target='_blank';a.rel='noopener'
      controls.append(a,document.createElement('br'))
    }
    buttons(['Done','close','primary'])
  } else settingsPanel(kind==='sound'||kind==='skin'?kind:'play',sound,keys,mapId,skin,stopPreview)
}
export function reset(modsOnly:boolean,sound:Sound,skin:Skin){
  if(modsOnly)Object.assign(s,{auto:false,rate:1,noFail:false,mirror:false})
  else{previous=undefined;Object.assign(s,structuredClone(defaults));sound.volume(s);skin.clear()}
  saveSettings()
}

let previous:Pick<typeof s,'globalOffset'|'visualOffset'|'hits'|'tuned'>|undefined
function bindOptimiser(sound:Sound,stopPreview:()=>void){
  const block=node('section','optimiser')
  const header=node('div','row')
  const runButton=node('button','primary','Optimise')
  const value=node('strong','','Audio & display')
  const message=node('small')
  const fine=node('button','fine','Tap calibration')
  const undo=node('button','fine','Undo')
  header.append(value,runButton)
  block.append(header,message,fine,undo)
  controls.append(block)
  const refresh=()=>{
    if(s.tuned){
      value.textContent=s.tuned.hz+' Hz · '+s.tuned.outputMs+' ms audio'
      message.textContent='Audio delay compensated by the output clock. Display lead '+s.tuned.leadMs+' ms.'+
        (s.tuned.disabledHits&&!s.hits?' Hit sounds muted to avoid delayed feedback.':'')+
        (s.tuned.hitCorrection?' Tap correction '+s.tuned.hitCorrection+' ms.':'')
    }else{
      value.textContent='Audio & display'
      message.textContent='Measure audio and display latency.'
    }
    fine.hidden=!s.tuned
    undo.hidden=!previous
    for(const input of controls.querySelectorAll<HTMLInputElement>('input')){
      const label=input.getAttribute('aria-label')
      if(label==='Visual offset'||label==='Global audio offset'){
        input.value=String(label==='Visual offset'?s.visualOffset:s.globalOffset)
        input.dispatchEvent(new Event('input'))
      }
    }
  }
  async function tune(tap:boolean){
    binding=-1
    stopPreview()
    run?.abort()
    preview?.animate(false)
    const {signal}=run=new AbortController()
    const snapshot={globalOffset:s.globalOffset,visualOffset:s.visualOffset,tuned:s.tuned,hits:s.hits}
    const rest=Array.from(controls.children).filter(el=>el!==block) as HTMLElement[]
    for(const el of rest)el.inert=true
    runButton.disabled=fine.disabled=undo.disabled=true
    try{
      if(tap){
        if(!s.music||!s.master)throw new Error('Turn up music and master volume before tapping.')
        message.textContent='Tap Space in time with the clicks. The first two beats are a warm-up.'
        const diff=await tapCalibration(sound,signal,n=>message.textContent='Keep tapping Space with the clicks · '+n+' / 10')
        s.globalOffset=-diff
        s.visualOffset=s.tuned!.leadMs+diff
        s.tuned={...s.tuned!,hitCorrection:-diff}
      }else{
        runButton.textContent='Measuring…'
        message.textContent='Measuring the audio output and display clocks…'
        const sample=await measure(sound,signal)
        const delayed=sample.outputMs>76
        const hits=s.tuned?.disabledHits||s.hits
        s.hits=hits&&!delayed
        s.globalOffset=0
        s.visualOffset=sample.leadMs
        s.tuned={...sample,hitCorrection:0,disabledHits:delayed&&hits}
      }
      previous=snapshot
      saveSettings()
      refresh()
    }catch(error){
      if(!signal.aborted)message.textContent=error instanceof Error?error.message:String(error)
    }finally{
      if(!signal.aborted)preview?.animate(true)
      runButton.disabled=fine.disabled=undo.disabled=false
      runButton.textContent='Optimise'
      for(const el of rest)el.inert=false
    }
  }
  runButton.onclick=()=>void tune(false)
  fine.onclick=()=>void tune(true)
  undo.onclick=()=>{Object.assign(s,previous);previous=undefined;saveSettings();refresh()}
  refresh()
}
