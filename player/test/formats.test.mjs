// SPDX-License-Identifier: MPL-2.0
import assert from 'node:assert/strict'
import {test} from 'node:test'
import fs from 'node:fs/promises'
import {zipSync,strToU8,unzipSync} from 'fflate'
import {readPack} from '../src/pack.ts'
import {readZip} from '../src/skin.ts'
import {exportPack} from '../src/export.ts'
import {applyGeneratedScroll,Scroll} from '../src/scroll.ts'
import {quaver} from '../src/chart-formats.ts'

test('all launch charts retain lanes, chords, holds, music and credits across exports',async()=>{
  for(const entry of JSON.parse(await fs.readFile('demo/catalog.json'))){
    const first=await readPack(Uint8Array.from(await fs.readFile('demo/'+entry.pack)).buffer)
    const audio=first.files[first.charts[0].audio]
    for(const format of ['qp','osz','sm']){
      const {blob}=await exportPack(first,format)
      const second=await readPack(await blob.arrayBuffer())
      assert.equal(second.originalFormat,format)
      assert.equal(second.song.title,first.song.title)
      assert.equal(second.charts.length,first.charts.length)
      assert.equal(await second.files['credits.txt'].text(),await first.files['credits.txt'].text())
      assert.deepEqual(await second.files[second.charts[0].audio].arrayBuffer(),await audio.arrayBuffer())
      for(const [i,c] of first.charts.entries()){
        const next=second.charts[i]
        assert.deepEqual([...new Scroll(next).slopes],[1])
        assert.equal(next.count,c.count)
        assert.equal(next.holds,c.holds)
        assert.equal(next.tempos.length,c.tempos.length)
        for(const [j,n] of c.notes.entries()){
          const actual=next.notes[j]
          assert.equal(actual.lane,n.lane)
          const limit=format==='sm'?Math.ceil(30000/48/Math.min(...c.tempos.map(p=>p.bpm))):0
          assert.ok(Math.abs(n.t-actual.t)<=limit&&Math.abs(n.end-actual.end)<=limit)
        }
      }
    }
  }
})

test('generated maps keep a constant scroll on import, cached playback and re-export',async()=>{
  const source=(creator)=>zipSync({'song.mp3':new Uint8Array(8),'chart.qua':strToU8(`Mode: Keys4
Creator: ${creator}
AudioFile: song.mp3
TimingPoints:
- {StartTime: 0, Bpm: 120}
- {StartTime: 1000, Bpm: 180}
HitObjects:
- {StartTime: 750, Lane: 1, EndTime: 1350}
- {StartTime: 1800, Lane: 2}
`)}).buffer
  const other=await readPack(source('Human'))
  assert.deepEqual([...new Scroll(other.charts[0]).slopes],[1,1.5])
  const raw=source('mapgen')
  const fresh=await readPack(raw)
  const cached=structuredClone(other)
  cached.charts[0].creator='mapgen'
  for(const pack of [fresh,applyGeneratedScroll(cached)]){
    pack.archive=new Blob([raw])
    const scroll=new Scroll(pack.charts[0])
    assert.equal(scroll.position(1350)-scroll.position(750),600)
    assert.equal(pack.charts[0].tempos.length,2)
    const {blob}=await exportPack(pack,'qp')
    const entries=unzipSync(new Uint8Array(await blob.arrayBuffer()))
    const name=Object.keys(entries).find(s=>s.endsWith('.qua'))
    const chart=quaver(new TextDecoder().decode(entries[name]),name)
    assert.equal(chart.relativeSpeed,false)
    assert.equal(chart.initial,1)
    assert.deepEqual(chart.velocities,[])
    assert.deepEqual(chart.notes,other.charts[0].notes)
  }
})

test('mixed-mode osu! pack imports only mania, with nested media and timing',async()=>{
  const text='osu file format v14\n[General]\nAudioFilename: sound.mp3\nMode: 3\n[Metadata]\nTitle: Sample\nArtist: Test\nVersion: 7K\n[Difficulty]\nCircleSize: 7\n[Events]\n0,0,"image.jpg",0,0\n[TimingPoints]\n0,500,4,0,0,0,1,0\n500,-50,4,0,0,0,0,0\n[HitObjects]\n0,192,500,5,0\n511,192,1000,128,0,1700:0:0:0:0:'
  const pack=await readPack(zipSync({'Set/chart.osu':strToU8(text),'Set/easy.osu':strToU8(text.replace('Mode: 3','Mode: 0')),'Set/SOUND.mp3':new Uint8Array(4),'Set/image.JPG':new Uint8Array(8)}).buffer)
  assert.equal(pack.charts.length,1)
  const [chart]=pack.charts
  assert.deepEqual(chart.notes.map(n=>[n.lane,n.t,n.end]),[[0,500,0],[6,1000,1700]])
  assert.equal(chart.background,'set/image.jpg')
  assert.deepEqual(chart.velocities,[{t:500,multiplier:2}])
  await assert.rejects(exportPack(pack,'sm'),/4 keys/)
  const back=await readPack(await (await exportPack(pack,'qp')).blob.arrayBuffer())
  assert.equal(back.charts[0].keys,7)
  assert.deepEqual(back.charts[0].velocities,chart.velocities)
})

test('StepMania folder packs keep song boundaries, offsets, BPM changes, stops and mines',async()=>{
  const archive={}
  for(const title of ['One','Two']){
    archive[title+'/song.sm']=strToU8('#TITLE:'+title+';#MUSIC:song.ogg;#OFFSET:-0.1;#BPMS:0=120,2=60;#STOPS:1=0.25;#NOTES:dance-single::Hard:11:0,0,0,0,0:\n2000\n0100\n3000\n000M\n;')
    archive[title+'/song.ogg']=new Uint8Array([0])
  }
  const {maps}=readZip(zipSync(archive).buffer)
  assert.equal(maps.length,2)
  const [one,two]=await Promise.all(maps.map(readPack))
  assert.equal(one.song.title,'One')
  assert.equal(two.song.title,'Two')
  assert.deepEqual(one.charts[0].notes.map(n=>[n.lane,n.t,n.end,n.mine]),[[0,100,1350,false],[1,600,0,false],[3,2350,0,true]])
  await assert.rejects(exportPack(one,'osz'),/stopped/)
  const bytes=unzipSync(new Uint8Array(await (await exportPack(one,'qp')).blob.arrayBuffer()))
  assert.ok(Object.keys(bytes).includes('audio0.ogg'))
})
