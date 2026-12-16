// SPDX-License-Identifier: MPL-2.0
import {createIcons,createElement,House,FolderUp,AudioLines,CirclePlay,FileAudio,Download,Paintbrush,Volume2,Maximize,Search,Activity,Trophy,Layers3,ChevronLeft,Clock3,SkipBack,SkipForward,Play,Pause,Trash2,ArrowLeft,Settings,SlidersHorizontal,Eye,Shuffle,RotateCcw,X,Keyboard,Palette,MessageSquare,LayoutDashboard,Upload,Share2,Copy} from 'lucide'
export const icons={House,FolderUp,AudioLines,CirclePlay,FileAudio,Download,Paintbrush,Volume2,Maximize,Search,Activity,Trophy,Layers3,ChevronLeft,Clock3,SkipBack,SkipForward,Play,Pause,Trash2,ArrowLeft,Settings,SlidersHorizontal,Eye,Shuffle,RotateCcw,X,Keyboard,Palette,MessageSquare,LayoutDashboard,Upload,Share2,Copy}
export const icon=(name:keyof typeof icons)=>createElement(icons[name])
export function setupIcons(){createIcons({icons})}
export const $=<T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T
export const input=(id:string)=>$<HTMLInputElement>(id)
export const button=(id:string)=>$<HTMLButtonElement>(id)
export function node<K extends keyof HTMLElementTagNameMap>(tag:K,cls='',text?:string){
  const element=document.createElement(tag)
  if(cls)element.className=cls
  if(text!==undefined)element.textContent=text
  return element
}
let timeout=0
export function toast(message:string){
  const box=$('toast')
  box.textContent=message
  box.hidden=false
  clearTimeout(timeout)
  timeout=window.setTimeout(()=>box.hidden=true,3400)
}
export const tell=(err:unknown)=>toast(err instanceof Error?err.message:String(err))
export const rateText=(rate:number)=>rate.toFixed(2)+'x'
