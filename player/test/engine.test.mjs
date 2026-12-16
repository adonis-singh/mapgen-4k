import {test} from 'node:test'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readPack} from '../src/pack.ts'
import {mergeLibrary} from '../src/catalog.ts'
import {Play,Score,judge} from '../src/score.ts'
import {AudioClock,hitVoice,instruments,synthesize} from '../src/audio.ts'
import {defaults} from '../src/types.ts'
import fs from 'node:fs/promises'
import {zipSync,strToU8} from 'fflate'
const privateLibrary=process.env.MAPGEN_PRIVATE==='1'
const dist=privateLibrary?'dist/':'dist-demo/'
const manifest=JSON.parse(await fs.readFile(dist+'catalog.json'))
test('key modes keep independent note and hit sound choices',()=>{
 const {notes,voices}=structuredClone(defaults)
 notes.palettes[4].tap[0]='#f00'
 assert.notEqual(notes.palettes[4].hold[0],'#f00')
 assert.notEqual(notes.palettes[7].tap[0],'#f00')
 voices.tap='wood'
 voices.lanes[4][0]='recording'
 voices.lanes[4][1]='off'
 assert.equal(hitVoice(voices,4,0,false),'recording')
 assert.equal(hitVoice(voices,4,1,false),'off')
 assert.equal(hitVoice(voices,7,0,false),'wood')
 assert.equal(hitVoice(voices,4,0,true),'off')
 voices.release='match'
 assert.equal(hitVoice(voices,4,0,true),'recording')
 assert.equal(hitVoice(voices,4,1,true),'off')
 voices.release='bell'
 assert.equal(hitVoice(voices,4,0,true),'bell')
})
test('built-in sounds are distinct, short and normalized at both device rates',()=>{
 for(const rate of [44100,48000]){
  const hashes=new Set()
  for(const id of Object.keys(instruments)){
   const data=synthesize(id,rate)
   assert.ok(data.length<=rate*.3)
   assert.ok(data.every(n=>Math.abs(n)<=1))
   assert.ok(data.some(n=>Math.abs(n)>.25))
   hashes.add(createHash('sha256').update(data).digest('hex'))
  }
  assert.equal(hashes.size,Object.keys(instruments).length)
 }
})
const load=async song=>readPack(Uint8Array.from(await fs.readFile(dist+song.url)).buffer)
test('all bundled charts finish with exact autoplay totals',async()=>{
 let count=0
 for(const song of manifest) {
  const pack=await load(song)
  for(const chart of pack.charts) {
   const scroll=new Scroll(chart)
   assert.deepEqual([...scroll.slopes],[1])
   for(const {t} of chart.tempos){
     assert.equal(scroll.position(t-50),t-50)
     assert.equal(scroll.position(t+50),t+50)
   }
   const game=new Play(chart,1,false,true,()=>{})
   game.tick(chart.duration+500)
   assert.equal(game.score.score,1000000)
   assert.equal(game.score.total,chart.count+chart.holds)
   count++
  }
 }
 assert.equal(count,manifest.length*3)
})
test('one current mapset per recording with three difficulty targets',async()=>{
 assert.equal(manifest.length,privateLibrary?17:6)
 const launch=JSON.parse(await fs.readFile('demo/catalog.json'))
 assert.equal(new Set(manifest.map(s=>s.slug)).size,manifest.length)
 const recordings=new Set()
 for(const song of manifest){
  const pack=await load(song)
  const audio=pack.files[pack.charts[0].audio]
  recordings.add(createHash('sha256').update(new Uint8Array(await audio.arrayBuffer())).digest('hex'))
  assert.equal(song.id,pack.song.id)
  const entry=launch.find(e=>e.title===song.title)
  const targets=entry?entry.targets:[10.5,12,13.5]
  assert.deepEqual(pack.charts.map(c=>Number(c.name.match(/\(([\d.]+)\)$/)[1])),targets)
  if(entry)assert.ok(pack.files['credits.txt'])
  if(entry?.art==='grieg'){
    assert.deepEqual(pack.charts.map(c=>c.rating.toFixed(2)),['10.12','10.94','12.53'])
  }else assert.ok(pack.charts.every((c,i)=>c.keys===4&&Math.abs(c.rating-targets[i])<1))
 }
 assert.equal(recordings.size,manifest.length)
 if(privateLibrary){
  const bundle=readZip(Uint8Array.from(await fs.readFile(dist+'Mapgen-4K.zip')).buffer)
  assert.deepEqual(bundle.maps.map(b=>createHash('sha256').update(new Uint8Array(b)).digest('hex')),manifest.map(s=>s.id))
 }
})
test('upgrading a local export keeps unrelated maps and uses only the new chart ID',()=>{
 const old=Object.freeze({title:'Example',id:'old',added:17})
 const shared=Object.freeze({...old,id:'new',added:0,replaces:['old','prior'],url:'maps/new.qp'})
 const independent=Object.freeze({...old,id:'someone-else',added:20})
 const newer={...shared,url:undefined,added:19}
 const result=mergeLibrary([shared],[old,independent,newer])
 assert.deepEqual(result,[{...shared,added:19},independent])
 assert.deepEqual(mergeLibrary([shared],[old]),[{...shared,added:17}])
 assert.deepEqual(mergeLibrary([shared],[{...old,id:'prior'}]),[{...shared,added:17}])
 assert.deepEqual(mergeLibrary([], [old]),[old])
 assert.equal(old.id,'old')
})
test('Quaver score vectors for 592 judgments',()=>{
 const scores=[1000000,782592,673889,43481,586926,0]
 for (const j of [0,1,2,3,4,5]){
  const s=new Score(592,81284,1)
  for(let n=0;n<592;n++)s.add(j)
  assert.equal(s.score,scores[j])
 }
})
test('Standard* tap and tail windows, symmetric boundaries',()=>{
 for(const sign of [-1,1]){
  assert.deepEqual([0,18,19,43,44,76,77,106,107,127,128,164,165].map(t=>judge(t*sign)),[0,0,1,1,2,2,3,3,4,4,5,5,-1])
  assert.deepEqual([0,27,28,64,65,114,115,190,191].map(t=>judge(t*sign,true)),[0,0,1,1,2,2,3,3,-1])
 }
})
const sample=(rate=1,mirror=false)=>new Play({keys:4,count:2,holds:1,duration:2000,notes:[{t:500,lane:0,end:800},{t:1000,lane:1,end:0}]},rate,mirror,false,()=>{})
test('ghost presses, duplicate downs, tap and hold releases',()=>{
 const g=sample()
 g.input(0,true,314);g.input(0,false,430);g.input(0,true,500);g.input(0,true,504)
 assert.equal(g.score.total,1)
 g.input(0,false,800);g.input(1,true,1000);g.tick(1200)
 assert.equal(g.score.combo,3)
 assert.equal(g.score.score,1000000)
})
test('missed head counts twice, overdue tail awards Good, early lift misses',()=>{
 const a=sample();a.tick(628);assert.equal(a.score.counts[5],2)
 const b=sample();b.input(0,true,500);b.tick(991);assert.equal(b.score.counts[3],1)
 const c=sample();c.input(0,true,500);c.input(0,false,600);assert.equal(c.score.counts[5],1)
})
test('rate adjusts song time and mirror swaps lanes',()=>{
 const a=sample(1.5,true);a.input(3,true,527);a.input(3,false,800);a.input(2,true,1000);assert.equal(a.score.score,1000000)
})
test('unknown or broken chart packs report the error',async()=>{
 await assert.rejects(readPack(zipSync({'empty.txt':strToU8('bad')}).buffer),/containing/)
 await assert.rejects(readPack(zipSync({'a.qua':strToU8('Mode: Keys4\nAudioFile: missing.ogg')}).buffer),/Missing audio/)
})
import {normalizeVelocity} from '../src/pack.ts'
import {readZip} from '../src/skin.ts'
import {Highway,Scroll,lowerBound} from '../src/scroll.ts'
test('tempo reset and same-time slider changes follow a continuous position curve',()=>{
 const tempos=[{bpm:120,t:0,beats:4},{bpm:180,t:1000,beats:4},{bpm:120,t:2000,beats:4}]
 const sv=normalizeVelocity(tempos,[{t:500,multiplier:3},{t:1000,multiplier:2}],120)
 assert.equal(sv.initial,1)
 const scroll=new Scroll({tempos,...sv,duration:2600})
 assert.deepEqual([0,500,700,1000,1500,2000,2100].map(t=>scroll.position(t)),[0,500,1100,2000,3500,5000,5100])
})
test('visibility includes holds spanning the screen and reverse velocity',()=>{
 const notes=[{t:10,end:190,lane:1},{t:80,end:0,lane:2},{t:40,end:0,lane:0}]
 const highway=new Highway({tempos:[],initial:1,velocities:[{t:150,multiplier:-1}]},notes)
 assert.equal(highway.position(190),110)
 assert.equal(lowerBound(highway.ends,100),0)
 assert.equal(lowerBound(highway.ends,120),3)
})
test('a zip of mapsets imports as multiple packs',async()=>{
 const data=await fs.readFile(dist+manifest[0].url)
 const zip=zipSync({'one.qp':data,'subfolder/two.qp':data,'__MACOSX/._one.qp':data},{level:0})
 const found=readZip(zip.buffer)
 assert.equal(found.maps.length,2)
 assert.equal((await readPack(found.maps[1])).song.id,manifest[0].id)
})
test('Bar ZIP only uses requested skin files, even if it includes nested QP files',()=>{
 const files={'sample.qp':new Uint8Array(4),'Textures/Skins/Arrow/Keys4/HitObjects/note-hitobject-1.png':new Uint8Array(8)}
 for(const type of ['note-hitobject','note-holdbody','note-holdend','receptor-down','receptor-up'])for(let n=1;n<=4;n++)
   files['Quaver-develop/Textures/Skins/Bar/Keys4/'+(type.startsWith('note')?'HitObjects/':'Receptors/')+type+'-'+n+'.png']=new Uint8Array(2)
 const skin=readZip(zipSync(files).buffer).skin
 assert.equal(Object.keys(skin).length,20)
 assert.equal(skin['4/note-hitobject-1'].size,2)
})
import {displayTiming,tapResult} from '../src/calibrate.ts'
test('callback jitter does not change note velocity or input timing',()=>{
 const clock=new AudioClock()
 const ctx={currentTime:0,getOutputTimestamp:()=>({contextTime:1,performanceTime:1010})}
 for(const rate of [1,1.5]){
   clock.reset(ctx,0,rate)
   for(let i=0;i<200;i++)clock.visualAt(i*16,i*16+3)
   const before=clock.visualAt(3200,3203)
   const after=clock.visualAt(3216,3229)
   assert.ok(Math.abs((after-before)/rate-16)<.11)
   assert.ok(Math.abs(before/rate-3193)<.01)
   assert.equal(clock.at(3229),3219*rate)
 }
})
test('Optimise measures 60 and 120 Hz without applying device delay twice',()=>{
 assert.deepEqual(displayTiming([16.67,16.66,33.34,16.67,16.68],[2,2,2,2,12],[174,171,173,169,174]),{hz:60,leadMs:15,outputMs:173})
 assert.deepEqual(displayTiming([8.33,8.34,8.33],[1,1,1],[9,9,10]),{hz:120,leadMs:7,outputMs:9})
 assert.equal(tapResult([15,16,15,12,16,140,9]),15)
 assert.throws(()=>tapResult([4,3]),/six/)
 assert.throws(()=>tapResult([140,-130,-86,64,140,-33]),/uneven/)
})
