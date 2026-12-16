// SPDX-License-Identifier: MPL-2.0
// Copyright (c) Swan & The Quaver Team <support@quavergame.com>. Adapted for Mapgen.
// Local-play adaptation of SelectionScreenView and its mapset/difficulty lists.
import {clamp,clock,difficultyColor,packFile,chartFile,type Song,type Pack,type Result,type Level} from './types.ts'
import {library,unpack,unpackLoose,settings as s,saveSettings,fetchPack} from './store.ts'
import {mergeLibrary} from './catalog.ts'
import {Skin} from './skin.ts'
import {Sound} from './audio.ts'
import {Session} from './game.ts'
import {canShare,showShare,openShared} from './share.ts'
import {mapMaker} from './create.ts'
import {displayResults,scoreRow} from './results.ts'
import {panel,showOptions,showExport,reset,rebind} from './options.ts'
import {$,input,node,button,toast,tell,setupIcons,icon,rateText} from './dom.ts'

setupIcons()
const openLibrary=document.querySelector<HTMLButtonElement>('#home [data-action="library"]')!
const skin=new Skin(),sound=new Sound(s,skin)
type Screen='home'|'library'|'game'|'results'
type Entry={song:Song,index:number}
let screen:Screen='library'
let songs:Song[]=[],scores:Result[]=[],rows:Entry[]=[]
let song:Song,index=0,expanded=false,pack:Pack|undefined
let session:Session|undefined
let importing=false,ready=false,previewing=false,launching=false
let pending:Promise<void>,controller:AbortController
let lastResult:Result|undefined
let artUrl='',previewTimer=0,previewPosition=0
let operation=0
const search=input('search'),tracks=$('tracks'),seek=input('seek')
const sort=$<HTMLSelectElement>('sort'),group=$<HTMLSelectElement>('group'),mode=$<HTMLSelectElement>('mode')
const memo=()=>song.id+'-'+index
const level=()=>song.levels[index]
const maker=STATIC_DEMO?null:mapMaker(()=>!session&&!launching&&!importing&&!panel.open&&screen!=='results',installMap)
const selectedIndex=(x:Song,id=x.id)=>{
  const remembered=Number(localStorage.getItem('level-'+id)??-1)
  const options=x.levels.map((_,i)=>i).filter(i=>!+mode.value||x.levels[i].keys===+mode.value)
  if(options.includes(remembered))return remembered
  const automatic=options.find(i=>x.levels[i].name==='Auto')
  if(automatic!==undefined)return automatic
  return options.reduce((a,b)=>Math.abs((x.levels[a].rating??0)-12)<=Math.abs((x.levels[b].rating??0)-12)?a:b,options[0]??0)
}
function setView(next:Screen){
  screen=next
  for(const name of ['home','library','game','results'])$(name).hidden=name!==next
  document.body.dataset.screen=next
  if(document.activeElement instanceof HTMLElement)document.activeElement.blur()
}
const decor=(x:Song)=>x.wall?'url("'+x.wall+'")':'url("scape'+(x.theme??(parseInt(x.id.slice(0,4),16)%6))+'.svg")'
function installedModes(){
  const current=mode.value
  mode.replaceChildren(new Option('All modes','0'))
  const modes=[...new Set(songs.flatMap(x=>x.levels.map(c=>c.keys)))].sort((a,b)=>a-b)
  for(const k of modes)mode.add(new Option(k+' Keys',String(k)))
  mode.parentElement!.hidden=modes.length<2
  mode.value=modes.includes(+current)?current:'0'
}
function mods(){
  $('modsLabel').textContent=[s.rate!==1?rateText(s.rate):'',s.mirror?'MR':'',s.noFail?'NF':'',s.auto?'AT':''].filter(Boolean).join(' ')
}
function setMusicIcon(active:boolean){
  $('previewSong').replaceChildren(icon(active?'Pause':'Play'))
  $('previewSong').setAttribute('aria-label',active?'Pause song':'Play song')
}
function stopMusic(){
  clearInterval(previewTimer)
  if(previewing){
    previewPosition=Math.max(0,sound.time())
    sound.stop()
  }
  previewing=false
  setMusicIcon(false)
}
async function music(seekTo?:number){
  if(!song||session||launching)return
  const serial=operation
  await sound.unlock()
  if(previewing&&seekTo===undefined){stopMusic();return}
  await pending
  if(serial!==operation||!ready||session||launching)return
  if(previewing)stopMusic()
  const at=seekTo??previewPosition
  sound.play(at>=sound.duration?0:at,s.rate)
  previewing=true
  setMusicIcon(true)
  previewTimer=window.setInterval(()=>{
    if(!previewing)return
    const ms=Math.max(0,sound.time())
    seek.value=String(ms)
    $('atTime').textContent=clock(ms)
    if(ms>=sound.duration){stopMusic();previewPosition=0;seek.value='0';$('atTime').textContent='0:00'}
  },100)
}
function songArt(){
  const source=pack?.files[level().background]
  document.documentElement.style.removeProperty('--custom-art')
  if(artUrl){URL.revokeObjectURL(artUrl);artUrl=''}
  if(source){
    artUrl=URL.createObjectURL(source)
    document.documentElement.style.setProperty('--custom-art','url("'+artUrl+'")')
    document.documentElement.style.setProperty('--wall','url("'+artUrl+'")')
  }else document.documentElement.style.setProperty('--wall',decor(song))
}
function refreshScores(){
  const records=scores.filter(r=>(r.songId===song.id||r.songId===song.sameNotesAs)&&r.index===index)
    .sort((a,b)=>b.score-a.score||b.date-a.date)
  const render=(r:Result)=>scoreRow(r,()=>{stopMusic();lastResult=r;setView('results');displayResults(r,song)})
  $('scores').parentElement!.hidden=records.length===0
  $('scores').replaceChildren(...records.map(render))
  const best=records.find(r=>!r.failed)
  $('best').parentElement!.hidden=!best
  $('best').replaceChildren(...(best?[render(best)]:[]))
  const sleeve=$<HTMLImageElement>('sleeve')
  sleeve.hidden=!!records.length||!song.cover
  if(song.cover)sleeve.src=song.cover
}
function ratingLabel(level:Level){
  return level.rating===null?level.keys+'K':level.rating.toFixed(2)
}
function difficultyName(c:Level){return c.name.replace(/\s*\(\d+(\.\d+)?\)$/,'')}
function showInfo(){
  $('songTitle').textContent=song.title
  $('songArtist').textContent=song.artist
  $('length').textContent=clock(level().duration/s.rate)
  $('bpm').textContent=String(+(level().bpm*s.rate).toFixed(2))
  $('noteCount').textContent=String(level().count)
  $('levels').replaceChildren(...song.levels.map((c,i)=>{
    const b=node('button','level'+(i===index?' selected':''))
    b.style.setProperty('--level',difficultyColor(c.rating))
    b.title=c.name+' · '+c.count+' notes, '+c.holds+' holds'
    b.setAttribute('aria-pressed',String(i===index))
    b.append(node('strong','',ratingLabel(c)),node('span','',difficultyName(c)))
    b.onclick=()=>i===index?void start():select(song,i,true)
    return b
  }).filter((_,i)=>!+mode.value||song.levels[i].keys===+mode.value))
  $('remove').hidden=!!song.url
  $('endTime').textContent=clock(level().duration)
  refreshScores();mods()
}
function visibleRows():Entry[]{
  const query=search.value.trim().toLowerCase().split(/\s+/)
  const entries:Entry[]=[]
  for(const item of expanded?[song]:songs){
    const indices=expanded||group.value==='levels'?item.levels.map((_,i)=>i):[-1]
    for(const i of indices){
      const levels=i<0?item.levels:[item.levels[i]]
      if(+mode.value&&!levels.some(v=>v.keys===+mode.value))continue
      const haystack=[item.title,item.artist,...levels.flatMap(c=>[c.name,c.creator,c.keys+'k'])].join(' ').toLowerCase()
      if(!expanded&&!query.every(word=>haystack.includes(word)))continue
      entries.push({song:item,index:i})
    }
  }
  if(!expanded)entries.sort((a,b)=>{
    const k=sort.value
    if(k==='title'||k==='artist')return a.song[k].localeCompare(b.song[k])
    if(k==='rating'||k==='duration'||k==='bpm'){
      return (a.song.levels[Math.max(0,a.index)][k]??0)-(b.song.levels[Math.max(0,b.index)][k]??0)
    }
    return b.song.added-a.song.added
  })
  return entries
}
function rowSelected(row:Entry){return row.song.id===song?.id&&(row.index===-1||index===row.index)}
function focusRow(scroll:boolean){
  for(let i=0;i<rows.length;i++){
    const b=tracks.children[i] as HTMLElement
    const selected=rowSelected(rows[i])
    b.classList.toggle('selected',selected)
    b.setAttribute('aria-pressed',String(selected))
    if(selected&&scroll)b.scrollIntoView({block:'nearest',inline:'nearest'})
  }
}
function paintList(scroll=false){
  rows=visibleRows()
  $('available').textContent=rows.length+' '+(expanded||group.value==='levels'?'map':'mapset')+(rows.length===1?'':'s')
  $('empty').hidden=rows.length>0
  $('mapHeading').hidden=!expanded
  $('mapHeadingTitle').textContent=expanded?song.title:''
  tracks.replaceChildren(...rows.map(entry=>{
    const item=entry.song,lvl=item.levels[Math.max(0,entry.index)]
    const card=node('button','track')
    const text=node('span','track-copy')
    const label=entry.index===-1?item.title:expanded?lvl.name:item.artist+' - '+item.title
    const name=node('strong','',label)
    if(expanded)name.style.color=difficultyColor(lvl.rating)
    const info=node('div')
    if(!expanded){
      const desc=node('b','',entry.index<0?item.artist:ratingLabel(lvl)+' · '+lvl.name)
      if(entry.index>=0)desc.style.color=difficultyColor(lvl.rating)
      info.append(desc)
    }
    if(expanded||!/^mapgen( v\d+)?$/i.test(lvl.creator)){
      if(!expanded)info.append(node('small','','│'))
      info.append(node('b','',lvl.creator))
    }
    text.append(name,info)
    const keys=node('span','track-keys')
    keys.append(node('span','mode',lvl.keys+'K'))
    if(entry.index===-1){
      const ticks=node('span','ticks')
      for(const chart of item.levels.slice(0,10)){
        const dash=node('i')
        dash.style.background=difficultyColor(chart.rating); ticks.append(dash)
      }
      keys.append(ticks)
    }else keys.append(node('strong','',ratingLabel(lvl)))
    card.append(text,keys)
    if(expanded){
      const graph=node('span','graph')
      const max=Math.max(...lvl.density)
      graph.style.setProperty('--level',difficultyColor(lvl.rating))
      for(const n of lvl.density){const col=node('i');col.style.height=n/max*100+'%';graph.append(col)}
      card.append(graph)
    }else{
      const cover=node('span','track-art')
      cover.style.backgroundImage=s.skin?'var(--default-banner, '+decor(item)+')':decor(item)
      const length=node('span','',clock(lvl.duration));length.prepend(icon('Clock3'));cover.append(length)
      card.append(cover)
    }
    card.onclick=()=>{
      if(rowSelected(entry))activate()
      else select(item,entry.index<0?selectedIndex(item):entry.index,true)
    }
    return card
  }))
  focusRow(scroll)
  button('play').disabled=!rows.length||!ready
}
function filter(){
  expanded=false
  paintList()
  if(rows.length&&!rows.some(rowSelected)){
    const first=rows[0];select(first.song,first.index<0?selectedIndex(first.song):first.index,previewing)
  }else if(song&&+mode.value&&level().keys!==+mode.value&&rows.length)select(song,selectedIndex(song),false)
}
function select(item:Song,i:number,listen:boolean){
  if(!item||session||launching)return
  const serial=++operation
  const previous=pack
  const oldAudio=pack?.files[level()?.audio]
  const same=previous?.song.id===item.id
  const keepPlaying=!!(previewing&&same&&previous!.files[item.levels[i].audio]===oldAudio)
  if(!keepPlaying)stopMusic()
  if(listen&&!keepPlaying)void sound.unlock().catch(tell)
  controller?.abort()
  controller=new AbortController()
  const signal=controller.signal
  song=item;index=i;pack=same?previous:undefined;ready=false
  $('download').hidden=true
  if(HOSTED)$('share').hidden=true
  localStorage.setItem('current',song.id);localStorage.setItem('level-'+song.id,String(i))
  button('play').disabled=true
  button('play').querySelector('span')!.textContent='Loading…'
  if(!keepPlaying){
    previewPosition=level().preview
    seek.max=String(level().duration);seek.value=String(previewPosition);$('atTime').textContent=clock(previewPosition)
  }
  songArt()
  showInfo();focusRow(true)
  pending=(async()=>{
    try{
      const selected=same?previous!:await fetchPack(item,signal)
      if(signal.aborted)return
      const chart=selected.charts[i]
      const decoded=await sound.load(selected.files[chart.audio])
      if(signal.aborted)return
      pack=selected
      $('download').hidden=!!item.playOnly
      if(HOSTED)$('share').hidden=!canShare(selected)
      seek.max=String(Math.round(decoded.duration*1000))
      $('endTime').textContent=clock(sound.duration)
      songArt()
      ready=true
      button('play').disabled=!rows.length
      button('play').querySelector('span')!.textContent='Play'
    }catch(error){
      if(!signal.aborted){tell(error);button('play').querySelector('span')!.textContent='Unavailable'}
    }
  })()
  if(listen&&!keepPlaying)void pending.then(()=>{if(serial===operation&&ready&&!launching&&!session)void music(previewPosition).catch(tell)})
}
function activate(){
  if(!rows.length)return
  if(!expanded&&group.value==='sets'&&song.levels.length>1){
    expanded=true;paintList(true)
  }else void start()
}
function navigate(amount:number,levels=false){
  if(!rows.length)return
  if(levels){
    const valid=song.levels.map((_,i)=>i).filter(i=>!+mode.value||song.levels[i].keys===+mode.value)
    select(song,valid[(valid.indexOf(index)+amount+valid.length)%valid.length],true)
  }else{
    const j=rows.findIndex(rowSelected)
    const row=rows[(j+amount+rows.length)%rows.length]
    select(row.song,row.index<0?selectedIndex(row.song):row.index,true)
  }
}
function backToLibrary(){
  session?.stop();session=undefined
  stopMusic()
  if(!songs.length){setView('home');return}
  setView('library')
  mods()
  if(song)showInfo()
  paintList(true)
}
async function start(preview=false){
  if(!song||launching||importing)return
  launching=true
  try{
    session?.stop();session=undefined;stopMusic()
    await sound.unlock()
    if(!ready){$('busy').hidden=false;await pending}
    if(!ready||!pack)throw new Error('The map could not be loaded.')
    setView('game')
    session=new Session(pack.charts[index],song,index,sound,skin,preview,finish)
  }catch(e){setView('library');tell(e)}
  finally{launching=false;$('busy').hidden=true}
}
function finish(result:Result){
  const wasPreview=session?.preview
  if(result.failed)sound.hit('failure')
  session=undefined
  if(wasPreview){backToLibrary();return}
  if(!result.auto){
    scores.push(result)
    void library.score(result).catch(tell)
  }
  lastResult=result
  setView('results')
  displayResults(result,song)
}
function random(){
  if(expanded){expanded=false;paintList()}
  if(rows.length<2)return
  navigate(1+Math.floor(Math.random()*(rows.length-1)))
}
function showImported(item:Song,requested?:number){
  if(screen!=='library')setView('library')
  openLibrary.hidden=false
  if(location.search){
    const url=new URL(location.href)
    url.searchParams.delete('map')
    history.replaceState(null,'',url)
  }
  installedModes();mode.value='0';group.value='sets';sort.value='added'
  search.value='';expanded=false
  paintList()
  select(item,requested??selectedIndex(item),false)
}
async function installMap(file:Blob,focus:boolean){
  importing=true
  try{
    const result=await unpack(await file.arrayBuffer())
    result.archive=file
    await library.add(result)
    songs=[result.song,...songs.filter(s=>s.id!==result.song.id)]
    if(focus||!song)showImported(result.song)
    else {installedModes();paintList()}
  }finally{importing=false}
}
async function upload(files:File[]){
  if(!files.length||importing||session||launching)return
  panel.close();stopMusic()
  importing=true
  $('busy').hidden=false
  const errors:string[]=[]
  let last:Song|undefined,total=0
  const loose=files.filter(file=>!packFile(file.name))
  const save=async(value:Pack)=>{
    const existing=songs.find(x=>x.id===value.song.id||x.replaces?.includes(value.song.id))
    if(existing){last=existing;return}
    await library.add(value)
    songs.unshift(value.song);last=value.song;total++
  }
  if(loose.length){
    try{
      if(!loose.some(file=>chartFile(file.name)))throw new Error('Select a map file with its audio.')
      await save(await unpackLoose(loose))
    }catch(error){errors.push(error instanceof Error?error.message:String(error))}
  }
  for(const file of files.filter(f=>packFile(f.name))){
    try{
      $('busy').querySelector('span')!.textContent='Importing '+file.name
      const data=await file.arrayBuffer()
      const contents=file.name.toLowerCase().endsWith('.zip')?await unpack(data,true):{maps:[data]}
      if('skin' in contents){
        await skin.load(contents.skin,sound.ctx)
        await library.saveSkin(contents.skin)
        s.skin=true;saveSettings();toast('Bar skin loaded')
        continue
      }
      for(const chart of contents.maps){
        try{
          const archive=new Blob([chart],{type:'application/zip'})
          const value=await unpack(chart)
          value.archive=archive
          await save(value)
        }catch(e){errors.push(e instanceof Error?e.message:String(e))}
      }
    }catch(e){errors.push(e instanceof Error?e.message:String(e))}
  }
  if(last){
    showImported(last)
    toast(total?`Imported ${total} ${total===1?'mapset':'mapsets'}`:'Already in your library')
  }else paintList()
  if(errors.length)toast(errors.join(' · '))
  importing=false
  $('busy').hidden=true
  $('busy').querySelector('span')!.textContent='Loading…'
}
async function remove(){
  if(song.url)return
  const old=song
  await library.remove(old.id)
  songs=songs.filter(v=>v!==old)
  installedModes();mode.value='0';search.value='';expanded=false
  paintList()
  if(!songs.length){
    stopMusic()
    song=songs[0];pack=undefined;ready=false
    localStorage.removeItem('current')
    openLibrary.hidden=true
    setView('home')
    return
  }
  select(songs[0],selectedIndex(songs[0]),false)
}


function options(which:string){
  if(session&&!session.paused)session.pause()
  showOptions(which,sound,song?level().keys:4,song?memo():undefined,skin,stopMusic)
}
function back(){
  if(screen==='game'){
    if(session?.preview)backToLibrary()
    else if(session?.paused)void session.resume().catch(tell)
    else session?.pause()
  }else if(screen!=='library')backToLibrary()
  else if(expanded){expanded=false;paintList(true)}
  else if(search.value){search.value='';filter()}
  else setView('home')
}
async function toggleFullscreen(){
  if(document.fullscreenElement)await document.exitFullscreen()
  else await document.documentElement.requestFullscreen()
}
async function action(name:string){
  if(importing||launching)return
  switch(name){
    case 'create':stopMusic();maker?.open();break
    case 'share':if(HOSTED&&pack)showShare(pack,index);break
    case 'download':if(pack)showExport(pack);break
    case 'upload':input('pick').click();break
    case 'pickSkin':input('skinPick').click();break
    case 'options':case 'sound':case 'about':case 'skin':case 'mods':case 'remove':options(name);break
    case 'resetMods':case 'reset':reset(name==='resetMods',sound,skin);panel.close();break
    case 'confirmRemove':panel.close();await remove();break
    case 'library':backToLibrary();break
    case 'home':stopMusic();setView('home');break
    case 'close':panel.close();break
    case 'all':expanded=false;paintList(true);break
    case 'back':back();break
    case 'fullscreen':await toggleFullscreen();break
    case 'play':await start();break
    case 'retry':sound.hit('retry');await start();break
    case 'preview':await start(true);break
    case 'pause':session?.pause();break
    case 'resume':await session?.resume();break
    case 'skip':session?.skipIntro();break
    case 'random':random();break
    case 'clear':search.value='';mode.value='0';filter();break
    case 'music':await music();break
    case 'previous':navigate(-1);break
    case 'next':navigate(1);break
  }
}
document.addEventListener('click',e=>{
  const target=(e.target as Element).closest<HTMLElement>('[data-action]')
  if(target)void action(target.dataset.action!).catch(tell)
})
panel.addEventListener('close',()=>{
  if(session){
    session.resize()
    $('game').style.setProperty('--shade',String(s.dim/100))
    if(!s.fps)$('fps').textContent=''
  }
  if(screen==='library'&&song){
    showInfo();paintList()
    if(previewing&&sound.clock.rate!==s.rate)void music(sound.time()).catch(tell)
  }
})
panel.addEventListener('click',e=>{
  if(e.target===panel){
    const r=panel.getBoundingClientRect()
    if(e.clientX<r.x||e.clientX>r.right||e.clientY<r.y||e.clientY>r.bottom)panel.close()
  }
})
for(const id of ['pick','skinPick']){
  const field=input(id)
  field.onchange=()=>{
    const files=Array.from(field.files??[]);field.value=''
    void upload(files).catch(tell)
  }
}
window.addEventListener('dragover',e=>{
  e.preventDefault()
  if(!session&&!importing&&!panel.open&&!maker?.dialog.open)$('drop').hidden=false
})
window.addEventListener('dragleave',e=>{if(!e.relatedTarget)$('drop').hidden=true})
window.addEventListener('drop',e=>{
  e.preventDefault()
  $('drop').hidden=true
  if(session||importing||panel.open)return
  const files=Array.from(e.dataTransfer?.files??[])
  if(maker&&files.length===1&&!packFile(files[0].name)&&!chartFile(files[0].name)){stopMusic();maker.open(files[0])}
  else if(files.some(f=>packFile(f.name)||chartFile(f.name))){
    maker?.dialog.close()
    void upload(files).catch(tell)
  }
  else toast(STATIC_DEMO?'Import a map pack. Song generation requires the self-hosted player.':'Drop one song or a map pack.')
})
window.addEventListener('blur',()=>session?.pause())
document.addEventListener('visibilitychange',()=>{
  if(document.hidden){session?.pause();stopMusic()}
})
window.addEventListener('resize',()=>{
  session?.resize()
  if(screen==='results'&&lastResult)displayResults(lastResult,song)
})
window.addEventListener('pointermove',()=>session?.movePointer(),{passive:true})
window.addEventListener('keydown',e=>{
  if(maker?.dialog.open||rebind(e)||panel.open||importing||launching||!song)return
  if(e.ctrlKey||e.metaKey||e.altKey)return
  const code=e.code
  if(screen==='game'&&session){
    if(!session.paused && session.key(e,true)){e.preventDefault();return}
    if(session.paused&&(code==='ArrowDown'||code==='ArrowUp')){
      const actions=Array.from(document.querySelectorAll<HTMLButtonElement>('#paused button'))
      const i=actions.indexOf(document.activeElement as HTMLButtonElement)
      actions[(i+actions.length+(code==='ArrowDown'?1:-1))%actions.length].focus()
    }
    else if(!e.repeat&&code==='Escape')back()
    else if(!e.repeat&&code==='KeyQ'&&session.paused)backToLibrary()
    else if(!e.repeat&&(code==='Backquote'||code==='KeyR'&&session.paused))void start(session.preview)
    else if(!e.repeat&&session.paused&&code==='Enter'){
      if(document.activeElement instanceof HTMLButtonElement&&$('paused').contains(document.activeElement))document.activeElement.click()
      else void session.resume().catch(tell)
    }
    else if(code==='F3'||code==='F4')session.changeSpeed((code==='F4'?1:-1)*(e.shiftKey?.1:1))
    else if(code==='Equal'||code==='Minus'||code==='Digit0')session.changeOffset(code==='Digit0'?0:(code==='Equal'?1:-1)*(e.shiftKey?1:5))
    else if(code==='Space')session.skipIntro()
    else if(code==='F1')backToLibrary()
    else return
    e.preventDefault()
    return
  }
  if(document.activeElement===search){
    if(code==='Escape'){search.value='';filter();search.blur()}
    else if(code==='Enter'){search.blur();activate()}
    else if(code==='ArrowDown'||code==='ArrowUp'){search.blur();navigate(code==='ArrowDown'?1:-1)}
    else return
    e.preventDefault()
    return
  }
  if(document.activeElement instanceof HTMLSelectElement||document.activeElement===seek){
    if(code==='Escape')(document.activeElement as HTMLElement).blur()
    return
  }
  if(e.repeat&&!code.startsWith('Arrow'))return
  if(code==='Escape')back()
  else if(code==='Enter'){
    if(screen==='home')backToLibrary()
    else if(screen==='results')void start()
    else activate()
  }else if(code==='KeyR'&&screen==='results')void start()
  else if(code==='F1')options('options')
  else if(code==='F11')void toggleFullscreen().catch(tell)
  else if(screen!=='library')return
  else if(code==='ArrowDown'||code==='ArrowUp')navigate(code==='ArrowDown'?1:-1)
  else if(code==='ArrowRight'||code==='ArrowLeft')navigate(code==='ArrowRight'?1:-1,true)
  else if(code==='Space')void music().catch(tell)
  else if(code==='F2')random()
  else if(code==='F3')options('mods')
  else if(code==='F4')void start(true)
  else if(code==='Equal'||code==='Minus'){
    s.rate=clamp(Math.round((s.rate+(code==='Equal'?.05:-.05))*20)/20,.5,2)
    saveSettings();mods();showInfo();toast('Rate  '+rateText(s.rate))
    if(previewing)void music(sound.time()).catch(tell)
  }else if(code==='Slash')search.focus()
  else if(e.key.length===1){search.focus();search.value=e.key;filter()}
  else return
  e.preventDefault()
})
window.addEventListener('keyup',e=>{
  if(session&&!session.paused&&session.key(e,false))e.preventDefault()
})
search.oninput=filter
mode.onchange=group.onchange=sort.onchange=filter
seek.onchange=()=>{void music(+seek.value).catch(tell);seek.blur()}
async function init(){
  const [builtins,imported,records,samples]=await Promise.all([
    fetch('./catalog.json',{cache:'no-cache'}).then(async response=>{
      if(!response.ok)throw new Error('Could not load the song catalog')
      return response.json() as Promise<Song[]>
    }),library.list(),library.scores(),library.samples()
  ])
  for(const sample of samples)sound.addSample(sample,await sound.decodeSample(sample.file))
  scores=records
  songs=mergeLibrary(builtins,imported)
  const storedSkin=await library.skin()
  skin.available=!!storedSkin
  if(s.skin)await skin.load(storedSkin,sound.ctx)
  installedModes()
  // Previously shared, versioned song links now open the single current mapset.
  const url=new URL(location.href)
  const link=url.searchParams.get('map')
  const requested=link?.replace(/-(?:layers|groove|v7-grpo)$/,'')??null
  if(requested&&requested!==link){
    url.searchParams.set('map',requested)
    history.replaceState(null,'',url)
  }
  const current=localStorage.getItem('current')
  const item=songs.find(x=>x.slug===requested)??songs.find(x=>x.id===current||(current&&x.replaces?.includes(current)))??songs[0]
  paintList()
  openLibrary.hidden=!item
  if(item)select(item,selectedIndex(item,current&&item.replaces?.includes(current)?current:item.id),false)
  else setView('home')
  if(HOSTED){
    const receive=()=>{
      if(session||launching||importing||panel.open||maker?.dialog.open)return
      openShared(async (value,position)=>{
        const installed=songs.find(x=>x.id===value.song.id)
        if(!installed){
          await library.add(value)
          songs.unshift(value.song)
        }
        showImported(installed??value.song,position)
      })
    }
    window.addEventListener('hashchange',receive)
    receive()
  }
  maker?.resume()
}
void init().catch(error=>{ $('songTitle').textContent='Library unavailable';tell(error) })
