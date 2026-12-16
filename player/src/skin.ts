// SPDX-License-Identifier: MPL-2.0
// Copyright (c) Swan & The Quaver Team <support@quavergame.com>. Adapted for Mapgen.
// Bind filenames from Quaver.Shared/Skinning/SkinKeys.cs. Only read resources
// selected in the player's file picker. Nothing from this ZIP is served.
import {extract} from './pack.ts'
import {chartFile,packFile} from './types.ts'
import {zipSync} from 'fflate'
export type SkinFiles=Record<string,Blob>
const ui=['selected-mapset','deselected-mapset','leaderboard-scores-panel','personal-best-score-panel','filter-panel-gradient','default-banner','search-box','menu-border-background','menu-background-normal']
const match=(path:string)=>{
  const lane=path.match(/(?:^|\/)(?:textures\/skins\/bar\/)?keys(4|7)\/(?:hitobjects|receptors|stage)\/([\w-]+)\.png$/)
  if(lane&&!/\/skins\/(?!bar\/)/.test(path))return lane[1]+'/'+lane[2]
  const shared=path.match(/textures\/skins\/shared\/(?:judgements|grades|numbers|health)\/((?:judge|combo|health|grade-small|score|song-time)-[\w-]+|judgement-overlay)\.png$/)
  if(shared)return 'shared/'+shared[1]
  const menu=path.match(/textures\/ui\/(?:songselect|menu)\/([\w-]+)\.(?:png|jpg)$/)
  if(menu&&ui.includes(menu[1]))return 'ui/'+menu[1]
  const sound=path.match(/sfx\/gameplay\/sound-(hit|combobreak|failure|retry)\.wav$/)
  if(sound)return 'sfx/'+sound[1]
  return ''
}
export type ZipContents={skin:SkinFiles}|{maps:ArrayBuffer[]}
export function readZip(bytes:ArrayBuffer):ZipContents{
  const data=new Uint8Array(bytes)
  let hasSkin=false,hasChart=false
  const folders=new Set<string>()
  extract(data,path=>{
    if(match(path).startsWith('4/'))hasSkin=true
    if(chartFile(path))hasChart=true
    if(path.endsWith('.sm'))folders.add(path.slice(0,path.lastIndexOf('/')+1))
    return false
  },0)
  if(hasSkin)return {skin:readSkin(bytes)}
  if(folders.size>1){
    const groups=new Map<string,Record<string,Uint8Array>>()
    const entries=extract(data,path=>folders.has(path.slice(0,path.lastIndexOf('/')+1)),512*1024*1024)
    for(const [name,content] of Object.entries(entries)){
      const path=name.replaceAll('\\','/')
      const end=path.lastIndexOf('/')+1,dir=path.slice(0,end)
      if(end===path.length)continue
      if(!groups.has(dir))groups.set(dir,{})
      groups.get(dir)![path.slice(end)]=content
    }
    return {maps:[...groups.values()].map(files=>new Uint8Array(zipSync(files,{level:0,mtime:new Date(2000,0,1)})).buffer)}
  }
  if(hasChart)return {maps:[bytes]}
  const files=extract(data,name=>packFile(name),512*1024*1024)
  const maps=Object.values(files).map(file=>new Uint8Array(file).buffer)
  if(!maps.length)throw new Error('Choose a .qp, .osz, StepMania ZIP or Quaver Bar skin.')
  return {maps}
}
export function readSkin(bytes:ArrayBuffer):SkinFiles{
  const result:SkinFiles={}
  const members=extract(new Uint8Array(bytes),name=>!!match(name),48*1024*1024)
  for(const [name,data] of Object.entries(members)){
    const id=match(name.toLowerCase())
    result[id]=new Blob([new Uint8Array(data)],{type:name.endsWith('wav')?'audio/wav':name.endsWith('jpg')?'image/jpeg':'image/png'})
  }
  for(let i=1;i<=4;i++)for(const type of ['note-hitobject','note-holdbody','note-holdend','receptor-down','receptor-up']){
    if(!result['4/'+type+'-'+i])throw new Error('Select the full Quaver ZIP with its 4K Bar textures.')
  }
  return result
}
export class Skin {
  available=false
  images=new Map<string,ImageBitmap>()
  urls=new Map<string,string>()
  effects=new Map<string,AudioBuffer>()
  async load(files:SkinFiles,ctx:BaseAudioContext){
    const graphics=await Promise.all(Object.entries(files).filter(([id])=>!id.startsWith('sfx/')&&!id.startsWith('ui/')).map(async([id,data])=>[id,await createImageBitmap(data)] as const))
    const effects=await Promise.all(Object.entries(files).filter(([id])=>id.startsWith('sfx/')).map(async([id,data])=>[id.slice(4),await ctx.decodeAudioData(await data.arrayBuffer())] as const))
    this.clear()
    this.available=true
    this.images=new Map(graphics)
    this.effects=new Map(effects)
    for(const [id,file] of Object.entries(files))if(id.startsWith('ui/')||id.startsWith('shared/')){
      const url=URL.createObjectURL(file)
      this.urls.set(id,url)
      document.documentElement.style.setProperty('--'+id.split('/')[1],'url("'+url+'")')
    }
    document.body.classList.add('imported')
  }
  clear(){
    this.images.forEach(bitmap=>bitmap.close())
    this.images.clear()
    this.urls.forEach((url,id)=>{URL.revokeObjectURL(url);document.documentElement.style.removeProperty('--'+id.split('/')[1])})
    this.urls.clear()
    this.effects.clear()
    document.body.classList.remove('imported')
  }
}
