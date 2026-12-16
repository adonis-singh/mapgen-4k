import {artwork} from './art.mjs'
import {build} from 'esbuild'
import {mkdir,readFile,writeFile,copyFile,cp,rm,readdir,rename} from 'node:fs/promises'
import {createHash} from 'node:crypto'
import {zipSync} from 'fflate'
import {readPack} from '../src/pack.ts'
import {fileURLToPath} from 'node:url'

process.chdir(fileURLToPath(new URL('../',import.meta.url)))
const mode=process.argv[2]
if(!['--private','--release','--public','--demo'].includes(mode)||process.argv.length>3)throw new Error('Choose --private, --release, --public or --demo')
const release=mode==='--release',demo=mode==='--demo',hosted=mode==='--public'
const out=hosted?'dist-public':demo?'dist-demo':release?'dist-release':'dist'
const launch=release?[]:JSON.parse(await readFile('demo/catalog.json','utf8'))
const privateSongs=mode==='--private'?JSON.parse(await readFile('../out/current/metrics/recordings.json','utf8')):[]
const recordings=[...privateSongs,...launch]
const songs=[], packs={}
for(const {title,theme,pack,replaces,sameNotesAs,sha256,creator,art} of recordings){
  const raw=await readFile((art?'demo/':'../out/current/Quaver/')+pack)
  const {song,charts,files}=await readPack(Uint8Array.from(raw).buffer)
  const audio=await files[charts[0].audio].arrayBuffer()
  if(song.title!==title||createHash('sha256').update(new Uint8Array(audio)).digest('hex')!==sha256)
    throw new Error('Wrong recording for '+pack)
  for(const level of song.levels)level.creator=creator
  song.theme=theme
  if(art){
    song.cover=art+'-cover.webp'
    song.wall=art+'-wall.webp'
    if(hosted&&art==='light')song.playOnly=true
    if(art==='grieg')for(const level of song.levels)level.preview=101960
  }
  song.slug=title.toLowerCase().replace(/[^a-z0-9]+/g,'-').replace(/-$/,'')
  song.added=0
  song.url='maps/'+song.id.slice(0,20)+'.qp'
  song.sameNotesAs=sameNotesAs
  song.replaces=sameNotesAs?[sameNotesAs,...replaces]:replaces
  packs[pack]=raw
  songs.push(song)
  console.log(song.title,song.levels.map(c=>c.rating.toFixed(2)))
}
await rm(out,{recursive:true,force:true})
await mkdir(out)
await cp('public',out,{recursive:true})
if(!release){
  await mkdir(out+'/maps')
  await copyFile('demo/demo.txt',out+'/demo.txt')
  for(const {art} of launch)for(const kind of ['cover','wall']){
    const name=art+'-'+kind+'.webp'
    await copyFile('demo/'+name,out+'/'+name)
  }
  for(const [i,song] of songs.entries())await writeFile(out+'/'+song.url,packs[recordings[i].pack])
  if(mode==='--private')await writeFile(out+'/Mapgen-4K.zip',zipSync(packs,{level:0}))
}
await writeFile(out+'/catalog.json',JSON.stringify(songs))
await artwork(out)
await build({entryPoints:{app:'src/app.ts',import:'src/import.worker.ts'},bundle:true,format:'esm',target:'es2022',
  define:{HOSTED:String(hosted),STATIC_DEMO:String(demo),VIDEO_LINKS:String(hosted||mode==='--private')},minify:true,outdir:out,legalComments:'eof'})
let template=await readFile(out+'/index.html','utf8')
if(demo){
  template=template.replace(/\s*<button data-action="create".*?<\/button>/g,'')
    .replace(/<dialog id="maker"[\s\S]*?<\/dialog>/,'')
}else if(release){
  template=template.replace(/<div class="sources"[\s\S]*?<\/div>/,'').replace(/<div id="linkedSong"[\s\S]*?<\/div>/,'')
}
if(hosted){
  await copyFile('cloud/_headers',out+'/_headers')
  template=template.replace('Audio or video · 512 MB · 12 min max','Audio · 12 MB max · 10 sec to 5 min')
    .replace('accept="audio/*,video/*,','accept="audio/*,')
    .replace('YouTube or YouTube Music link</label>','YouTube or YouTube Music link</label><small>One public video · 10 sec to 5 min. Only use videos you have permission to download.</small>')
    .replace('<button type="submit" class="primary" id="makeNow"', '<small>Up to 3 difficulties per song · 3 songs per hour</small><small>Cloudflare and Mapgen process your audio. Unclaimed maps expire in 15 minutes.</small><button type="submit" class="primary" id="makeNow"')
}
await writeFile(out+'/index.html',template)
// Pin the HTML, styles, worker and game code to the same build. Clients
// with an older cached page also load this entry point at /app.js.
const hash=createHash('sha256')
for(const name of ['catalog.json','index.html','player.css','app.js','import.js','icon.svg'])hash.update(await readFile(out+'/'+name))
const version=hash.digest('hex').slice(0,16)
const page=(await readFile(out+'/index.html','utf8'))
  .replace('<html ', '<html data-build="'+version+'" ')
  .replaceAll('icon.svg','icon.svg?v='+version)
  .replace('player.css','player.css?v='+version)
  .replace('app.js','app.js?v='+version)
await writeFile(out+'/index.html',page)
await rename(out+'/app.js',out+'/player.js')
await writeFile(out+'/app.js',`const version='${version}'
const url=new URL(location.href)
if(document.documentElement.dataset.build!==version){
  url.searchParams.set('build',version)
  location.replace(url)
}else{
  if(url.searchParams.has('build')){url.searchParams.delete('build');history.replaceState(null,'',url)}
  await import('./player.js?v='+version)
}
`)
for(const family of ['inter','exo-2']){
  await copyFile('node_modules/@fontsource-variable/'+family+'/files/'+family+'-latin-wght-normal.woff2',out+'/'+family+'.woff2')
}
const source={}
for(const dir of ['src','scripts','public','test','server','demo','cloud','pages']){
  for(const entry of await readdir(dir,{withFileTypes:true})){
    if(entry.isFile()&&!entry.name.endsWith('.qp')&&!entry.name.endsWith('.webp')){
      const name=dir+'/'+entry.name
      source[name]=await readFile(name)
    }
  }
}
for(const name of ['LICENSE','NOTICE','package.json','package-lock.json','tsconfig.json','README.md','wrangler.jsonc'])source[name]=await readFile(name)
await mkdir(out+'/source')
await copyFile('LICENSE',out+'/source/LICENSE')
await writeFile(out+'/source.zip',zipSync(source,{mtime:new Date(2000,0,1)}))
const notices=[source.NOTICE.toString()]
for(const dep of ['@fontsource-variable/inter','@fontsource-variable/exo-2','lucide','fflate','yaml']){
  notices.push(dep+'\n'+await readFile('node_modules/'+dep+'/LICENSE','utf8'))
}
await writeFile(out+'/licenses.txt',notices.join('\n\n'))
