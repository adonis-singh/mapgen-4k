// SPDX-License-Identifier: MPL-2.0
import {readPack} from './pack.ts'
import {readZip} from './skin.ts'
import {exportPack} from './export.ts'
import {zipSync} from 'fflate'
self.onmessage=async({data:{id,bytes,skin,pack,format,loose}})=>{
  try{
    if(loose){
      const entries:Record<string,Uint8Array>={}
      for(const file of loose)entries[file.name]=new Uint8Array(await file.arrayBuffer())
      bytes=zipSync(entries,{level:0,mtime:new Date(2000,0,1)}).buffer
    }
    const result=pack?await exportPack(pack,format):skin?readZip(bytes):await readPack(bytes)
    if(loose&&'song' in result)result.archive=new Blob([bytes],{type:'application/zip'})
    self.postMessage({id,result})
  }catch(e){self.postMessage({id,error:e instanceof Error?e.message:String(e)})}
}
