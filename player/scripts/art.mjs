// Original landscape artwork for audio-only packs. All shapes are generated at build time.
import {writeFile} from 'node:fs/promises'
const palettes=[
  ['#090d2b','#3e286f','#cd457b','#ffa891','#fff5d5','#261740','#131331','#090c1d'],
  ['#09192c','#315176','#be7967','#ffc17f','#fff2bc','#372d43','#16203a','#090e20'],
  ['#132648','#824767','#ff8253','#ffcf80','#ffface','#8b4960','#3d2749','#160e26'],
  ['#041927','#115378','#3d96b7','#b8e3f6','#e6fbff','#255076','#13304a','#071627'],
  ['#121032','#40357c','#9687e5','#ffbdcb','#fff5ed','#4b4879','#222749','#10132c'],
  ['#291b37','#8d4451','#d87c5a','#ffd088','#ffdfa0','#a45145','#613344','#22182b']
]
export async function artwork(out){
  for(const [id,p] of palettes.entries()){
    let seed=id*42+398
    const rnd=()=>((seed=seed*16807%2147483647)/2147483647)
    const int=(n)=>Math.floor(rnd()*n)
    const W=1600, H=900
    const path=(d,c,o=1)=>`<path fill="${c}" opacity="${o}" d="${d}"/>`
    const line=(d,c,w=1,o=1)=>`<path stroke="${c}" stroke-width="${w}" fill="none" opacity="${o}" d="${d}"/>`
    const rect=(x,y,w,h,c,o=1)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}" opacity="${o}"/>`
    const circle=(x,y,r,c,o=1)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" opacity="${o}"/>`
    const sunx=[947,854,997,725,976,759][id], suny=[355,395,406,306,332,359][id]
    let svg=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900" width="1600" height="900">
    <defs>
      <linearGradient id="sky" x2="0" y2="1"><stop stop-color="${p[0]}"/><stop offset=".26" stop-color="${p[1]}"/><stop offset=".52" stop-color="${p[2]}"/><stop offset=".67" stop-color="${p[3]}"/><stop offset="1" stop-color="${p[0]}"/></linearGradient>
      <linearGradient id="sea" x2="0" y2="1"><stop stop-color="${p[2]}"/><stop offset=".3" stop-color="${p[5]}"/><stop offset="1" stop-color="${p[0]}"/></linearGradient>
      <radialGradient id="sun"><stop stop-color="${p[4]}"/><stop offset=".42" stop-color="${p[3]}" stop-opacity=".5"/><stop offset="1" stop-color="${p[3]}" stop-opacity="0"/></radialGradient>
      <linearGradient id="disk" x2="0" y2="1"><stop stop-color="${p[4]}"/><stop offset="1" stop-color="${p[3]}"/></linearGradient>
    </defs>`+rect(0,0,W,H,'url(#sky)')
    for(let i=0;i<320;i++)svg+=circle(int(W),int(405),i%13===0?2:1,'#fff',(.2+rnd()*.6).toFixed(2))
    svg+=circle(sunx,suny,520,'url(#sun)',.72)+circle(sunx,suny,[121,88,131,75,103,116][id],'url(#disk)')
    if(id===0)for(let i=0;i<7;i++)svg+=rect(sunx-130,suny+8+i*17,260,i+2,p[2],.72)
    if(id===4)for(let r of [132,141,203])svg+=`<circle cx="${sunx}" cy="${suny}" r="${r}" fill="none" stroke="#fff" stroke-width="2" opacity=".58"/>`
    for(let i=0;i<23;i++){
      const x=int(W+200)-150,y=160+int(340),w=int(350)+66
      svg+=path(`M${x} ${y}l${w*.24} -6 33 -3 ${w*.14} 3 ${w*.12} -3 ${w*.5} 8 -80 1 -11 4 -80 -2z`,i%3===0?p[1]:p[4],.13)
    }
    const ridge=(y,variation,c,step,offset=0)=>{
      let d=`M-100 910V${y}`
      for(let x=-90;x<=W+step;x+=step){
        const y1=y+offset+Math.round(Math.sin(x*.006+id)*variation*.4-rnd()*variation)
        d+=' L'+x+' '+y1
      }
      return path(d+'V910Z',c)
    }
    svg+=ridge(545,118,p[5],55)
    if(id===0||id===1){
      for(let k=0;k<3;k++){
        for(let x=-10;x<1610;){
          let w=18+int(70),y=566-int(k===0?246:174)-k*-36
          if(id===1&&k===1&&x>465&&x<550){
            y=237;w=103
            svg+=rect(x+14,y-28,75,30,p[6])+rect(x+34,y-80,34,72,p[6])+rect(x+48,y-159,5,100,p[6])
          }
          svg+=rect(x,y,w,690-y,p[5+Math.min(k,2)])
          if(rnd()<.6)svg+=rect(x+3,y-10,w/2,13,p[5+k])
          if(rnd()<.4)svg+=rect(x+w-10,y-40,2,47,p[5+k])
          for(let j=0;j<w-10;j+=10)for(let b=y+6;b<610;b+=14)if(rnd()<.37)svg+=rect(x+5+j,b,5,3,rnd()<.8?p[3]:'#94dffa',.67)
          x+=w+int(8)
        }
      }
    }
    if(id===3||id===4){
      for(let k=0;k<9;k++){
        const x=-100+k*212+int(90),y=205+int(212), wide=180+int(270)
        svg+=path(`M${x-wide} 620 L${x} ${y} L${x+wide} 620Z`,p[6])
        svg+=path(`M${x} ${y}l${-wide/2} ${(620-y)/2} 42 -26 25 6 27 -40 29 24 -14 -41 81 62 45 -4Z`,p[4],.55)
        svg+=path(`M${x} ${y} L${x+wide} 620 H${x-38}l86 -104 -73 -31 40 -56 -28 -42Z`,p[5],.77)
      }
      svg+=ridge(635,130,p[6],72)
    }
    if(id===5){
      for(let x=0;x<W;x+=190){
        const y=275+int(230)
        svg+=path(`M${x-120} 600l113 -88 L${x+12} ${y+20}l11 -2 6 -19 106 -6 5 17 20 9 14 112 18 2 13 80 137 95Z`,p[6])
        svg+=path(`M${x+120} ${y+4}l16 9 20 8 15 115 -17 40 1 32 -50 64 28 -156Z`,p[2],.8)
      }
    }
    const ground=id===1?635:570
    svg+=rect(0,ground,1600,900-ground,'url(#sea)')
    for(let i=0;i<320;i++){
      const frac=rnd()
      svg+=rect(int(W),ground+Math.floor(frac*310),int(90)+5,1+frac*3,p[7],.46)
      if(i<130)svg+=rect(sunx+int(100+frac*260)-50-frac*130,ground+Math.floor(frac*290),int(44)+7,1+frac*5,p[3],.53*(1-frac))
    }
    if(id===0||id===1){
      const offset=id===0?190:0
      for(let j=0;j<3;j++){
        const x=135+j*804-offset
        svg+=line(`M${x} 187q402 546 804 0`,p[7],8)
        for(let m=0;m<34;m++){
          let t=m/34
          svg+=line(`M${x+804*t} ${187+1092*t*(1-t)}V548`,p[7],2,.91)
        }
        svg+=rect(x-24,158,48,545,p[7])+rect(x-38,231,76,15,p[7])+rect(x-39,284,78,15,p[7])+rect(x-39,530,80,54,p[7])
        svg+=circle(x,159,4,'#ff616c')
      }
      svg+=rect(0,517,1600,35,p[7])+rect(0,511,1600,3,p[7])
      for(let i=0;i<95;i++)svg+=circle(i*18,517,2,p[4],.9)
      if(id===0){
        svg+=line('M-25 128L494 336M-20 142L350 301M1000 130L1417 269','#ffd1ef',2,.8)
        svg+=line('M0 530H665M1015 526H1600','#ff5487',4)
      }
    }
    if(id===2){
      for(const x of [51,295,1350,1490]){
        const y=170+int(190)
        svg+=line(`M${x-30} 802 Q${x-79} 423 ${x} ${y}`,p[7],22)
        for(let i=0;i<12;i++){
          const a=Math.PI*2*i/12
          const dx=Math.cos(a)*220,dy=150*Math.sin(a)
          svg+=path(`M${x} ${y}q${dx*.54} ${dy-110} ${dx} ${dy+77}q${-dx*.55} ${-dy-133} ${-dx} ${-dy-77}`,p[7])
        }
      }
      svg+=line('M484 337q16 -12 32 8q18 -17 37 -9M535 292q12 -10 23 5q16 -14 30 -9',p[6],4)
    }
    svg+=ridge(838,98,p[7],61)
    if(id===3||id===4){
      for(let i=0;i<145;i++){
        const x=int(1600),h=65+Math.round(330*Math.pow(Math.abs(x-800)/800,1.3)*rnd())
        for(let j=0;j<4;j++)svg+=path(`M${x} ${820-h+j*h*.19}l${-h*(.09+j*.03)} ${h*.48}h${h*(.18+j*.06)}Z`,p[7])
      }
    }
    svg+='</svg>'
    await writeFile(out+'/scape'+id+'.svg',svg)
  }
}
