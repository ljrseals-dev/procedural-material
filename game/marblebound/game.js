(() => {
"use strict";
const canvas=document.getElementById("game"),ctx=canvas.getContext("2d");
const W=32,H=24,T=48,worldW=W*T,worldH=H*T;
const families=["stone","wood","metal","ceramic","leather","fabric","snow","moss"];
const textures={},patterns={};
const status=document.getElementById("materialStatus"),overlay=document.getElementById("overlay");
const toastEl=document.getElementById("toast");
const hud={hearts:document.getElementById("hearts"),relics:document.getElementById("relics"),zone:document.getElementById("zone")};
let running=false,paused=false,won=false,last=0,toastTimer=0,shake=0;
const keys=new Set(),touchKeys=new Set();
const player={x:2.5*T,y:11.5*T,r:13,speed:190,hp:5,face:{x:1,y:0},attack:0,invuln:0};
const relicSpots=[[5,4],[9,19],[19,4],[26,7],[6,16],[21,18],[28,16],[25,21]];
const relics=relicSpots.map(([x,y],i)=>({x:(x+.5)*T,y:(y+.5)*T,id:i,got:false,phase:i*.9}));
const enemies=[
{x:8.5*T,y:7.5*T,hp:2,phase:0},{x:21.5*T,y:8.5*T,hp:2,phase:1.7},
{x:9.5*T,y:20.5*T,hp:2,phase:2.4},{x:25.5*T,y:17.5*T,hp:3,phase:3.2},
{x:18.5*T,y:3.5*T,hp:2,phase:4.1}
];
let tiles=[],obstacles=[],particles=[],time=0,score=0;
const rand=(x,y)=>{let n=Math.sin(x*127.1+y*311.7+410*74.7)*43758.5453;return n-Math.floor(n)};
function tileAt(x,y){if(x<0||y<0||x>=W||y>=H)return 1;return tiles[y][x]}
function isSolid(x,y){const t=tileAt(Math.floor(x/T),Math.floor(y/T));return t===1||t===2||t===3}
function blocked(x,y,r){return isSolid(x-r,y-r)||isSolid(x+r,y-r)||isSolid(x-r,y+r)||isSolid(x+r,y+r)}
function buildWorld(){
 tiles=Array.from({length:H},(_,y)=>Array.from({length:W},(_,x)=>{
  if(x===0||y===0||x===W-1||y===H-1)return 1;
  if(x>=14&&x<=16&&y!==11&&y!==12)return 3;
  if((x===13||x===17)&&y>2&&y<21&&rand(x,y)>.3)return 1;
  if(rand(x,y)>.965 && !(x<4&&y>9&&y<14) && !(x>27&&y>9&&y<14))return 2;
  if(x>23&&y<9)return 5;
  if(x<12&&y>14)return 6;
  if(rand(x+42,y+9)>.86)return 7;
  return 0;
 }));
 // Safe corridor through the map and guaranteed relic clearings.
 for(let x=1;x<W-1;x++){tiles[11][x]=0;tiles[12][x]=0;}
 for(let y=1;y<H-1;y++){tiles[y][2]=0;tiles[y][29]=0;}
 for(const [x,y] of relicSpots){for(let yy=y-1;yy<=y+1;yy++)for(let xx=x-1;xx<=x+1;xx++)if(xx>0&&yy>0&&xx<W-1&&yy<H-1&&tiles[yy][xx]!==3)tiles[yy][xx]=0;}
 tiles[11][14]=4;tiles[11][15]=4;tiles[11][16]=4;
}
function loadTextures(){
 let count=0,failed=0;
 for(const family of families){
  const img=new Image();img.onload=()=>{textures[family]=img;patterns[family]=ctx.createPattern(img,"repeat");count++;if(count+failed===families.length)textureStatus()};
  img.onerror=()=>{failed++;if(count+failed===families.length)textureStatus()};
  img.src="assets/materials/"+family+"/albedo.png";
 }
 function textureStatus(){status.textContent=count===8?"8/8 MATERIALS ONLINE":"FALLBACK MATERIALS · "+count+"/8";status.classList.toggle("warn",count!==8);buildSwatches()}
}
function buildSwatches(){
 const box=document.getElementById("swatches");box.innerHTML="";
 for(const f of families){const d=document.createElement("div");d.className="swatch";d.title=f;
  if(textures[f])d.style.backgroundImage="url('assets/materials/"+f+"/albedo.png')";
  else d.style.background=palette[f];box.appendChild(d)}
}
const palette={stone:"#796b5a",wood:"#805331",metal:"#84949a",ceramic:"#c7c2ad",leather:"#70442e",fabric:"#526b79",snow:"#d7e5ed",moss:"#526b3d"};
function tileFamily(t,x,y){if(t===1||t===2||t===0||t===7)return (x>22&&y<10)?"snow":(x<12&&y>14)?"moss":"stone";return t===3?"snow":t===4?"wood":t===5?"ceramic":"moss"}
function drawTile(x,y,t,cx,cy){
 const px=x*T-cx,py=y*T-cy,f=tileFamily(t,x,y),img=textures[f];
 if(t===3){ctx.fillStyle="#142c35";ctx.fillRect(px,py,T,T);ctx.fillStyle="#287b8a";ctx.fillRect(px+4,py+4,T-8,T-8);ctx.fillStyle="#7ad5d0";ctx.globalAlpha=.22+.1*Math.sin(time*3+x);ctx.fillRect(px+3,py+8,T-6,3);ctx.globalAlpha=1;return}
 if(t===1){ctx.fillStyle=img?palette.stone:"#6e655a";ctx.fillRect(px,py,T,T);if(img){ctx.save();ctx.beginPath();ctx.rect(px,py,T,T);ctx.clip();ctx.globalAlpha=.92;ctx.fillStyle=patterns[f];ctx.translate(px,py);ctx.fillRect(0,0,T,T);ctx.restore()}ctx.fillStyle="#26302b";ctx.fillRect(px,py,T,5);ctx.fillRect(px,py,5,T);ctx.strokeStyle="#242c27";ctx.strokeRect(px+2,py+2,T-4,T-4);return}
 if(t===2){ctx.fillStyle="#27342d";ctx.fillRect(px,py,T,T);ctx.fillStyle=patterns.stone||palette.stone;ctx.globalAlpha=.55;ctx.fillRect(px+5,py+5,T-10,T-10);ctx.globalAlpha=1;ctx.fillStyle="#4c463d";ctx.fillRect(px+8,py+8,T-16,T-16);return}
 const base=palette[f];ctx.fillStyle=base;ctx.fillRect(px,py,T,T);
 if(img&&patterns[f]){ctx.save();ctx.beginPath();ctx.rect(px,py,T,T);ctx.clip();ctx.globalAlpha=t===4?.95:.83;ctx.fillStyle=patterns[f];ctx.translate(px,py);ctx.fillRect(0,0,T,T);ctx.restore()}
 ctx.strokeStyle="#ffffff12";ctx.strokeRect(px+.5,py+.5,T-1,T-1);
 if(t===4){ctx.strokeStyle="#3b261c99";ctx.beginPath();ctx.moveTo(px+8,py+5);ctx.lineTo(px+8,py+T-5);ctx.moveTo(px+T-8,py+5);ctx.lineTo(px+T-8,py+T-5);ctx.stroke()}
 if(t===7){ctx.fillStyle="#c2d4a055";ctx.beginPath();ctx.arc(px+rand(x,y)*T,py+rand(y,x)*T,3,0,7);ctx.fill()}
}
function drawWorld(cx,cy){
 const x0=Math.max(0,Math.floor(cx/T)-1),x1=Math.min(W,Math.ceil((cx+canvas.width)/T)+1);
 const y0=Math.max(0,Math.floor(cy/T)-1),y1=Math.min(H,Math.ceil((cy+canvas.height)/T)+1);
 for(let y=y0;y<y1;y++)for(let x=x0;x<x1;x++)drawTile(x,y,tiles[y][x],cx,cy);
 // water shimmer and realm landmarks
 for(let y=1;y<H-1;y++)for(let x=14;x<=16;x++)if(tiles[y][x]===3){const px=x*T-cx,py=y*T-cy;ctx.fillStyle="#74d9dc22";ctx.fillRect(px+6+Math.sin(time*2+y)*5,py+12,18,2)}
 drawSanctuary(cx,cy);
}
function drawSanctuary(cx,cy){
 const x=29*T-cx,y=11*T-cy;
 ctx.save();ctx.translate(x,y);
 ctx.fillStyle="#c6d99b22";ctx.beginPath();ctx.arc(T/2,T/2,50+Math.sin(time*2)*4,0,Math.PI*2);ctx.fill();
 ctx.fillStyle="#b7c7a0";ctx.fillRect(5,5,38,38);ctx.fillStyle="#3a4a3d";ctx.fillRect(11,11,26,26);
 ctx.fillStyle=relics.every(r=>r.got)?"#e4f7a0":"#637c69";ctx.beginPath();ctx.arc(24,24,8+Math.sin(time*3)*2,0,7);ctx.fill();ctx.restore();
}
function drawRelics(cx,cy){
 for(const r of relics)if(!r.got){const x=r.x-cx,y=r.y-cy,bob=Math.sin(time*3+r.phase)*4;
 ctx.save();ctx.translate(x,y+bob);ctx.rotate(time*.7+r.phase);ctx.shadowBlur=20;ctx.shadowColor="#bce78b";ctx.fillStyle="#d8f3a5";ctx.beginPath();ctx.moveTo(0,-11);ctx.lineTo(8,0);ctx.lineTo(0,11);ctx.lineTo(-8,0);ctx.closePath();ctx.fill();ctx.shadowBlur=0;ctx.restore()}
}
function drawEnemies(cx,cy){
 for(const e of enemies)if(e.hp>0){const x=e.x-cx,y=e.y-cy;ctx.save();ctx.translate(x,y);ctx.shadowBlur=14;ctx.shadowColor="#e07d58";ctx.fillStyle="#6e3935";ctx.beginPath();ctx.arc(0,0,14,0,7);ctx.fill();ctx.shadowBlur=0;ctx.fillStyle="#f5c19b";ctx.fillRect(-6,-4,4,3);ctx.fillRect(3,-4,4,3);ctx.fillStyle="#2a1719";ctx.fillRect(-4,5,9,3);ctx.restore()}
}
function drawPlayer(cx,cy){
 const x=player.x-cx,y=player.y-cy;
 ctx.save();ctx.translate(x,y);ctx.fillStyle="#0008";ctx.beginPath();ctx.ellipse(0,10,13,6,0,0,7);ctx.fill();
 ctx.shadowBlur=18;ctx.shadowColor="#c5e3a0";ctx.fillStyle="#b8d49a";ctx.beginPath();ctx.arc(0,0,12,0,7);ctx.fill();ctx.shadowBlur=0;
 ctx.fillStyle="#263c36";ctx.beginPath();ctx.arc(0,-2,8,Math.PI,Math.PI*2);ctx.fill();
 ctx.fillStyle="#f3dfb4";ctx.fillRect(player.face.x>0?3:-7,-2,4,3);
 if(player.attack>0){ctx.strokeStyle="#e8f5b8";ctx.lineWidth=4;ctx.beginPath();ctx.arc(player.face.x*13,player.face.y*13,22,-1.3,1.3);ctx.stroke()}
 ctx.restore();
}
function drawParticles(cx,cy){
 for(const p of particles){ctx.globalAlpha=Math.max(0,p.life/p.max);ctx.fillStyle=p.color;ctx.fillRect(p.x-cx,p.y-cy,4,4)}
 ctx.globalAlpha=1;particles=particles.filter(p=>p.life>0);
}
function draw(){
 const cx=Math.max(0,Math.min(worldW-canvas.width,player.x-canvas.width/2));
 const cy=Math.max(0,Math.min(worldH-canvas.height,player.y-canvas.height/2));
 ctx.clearRect(0,0,canvas.width,canvas.height);drawWorld(cx,cy);drawRelics(cx,cy);drawEnemies(cx,cy);drawPlayer(cx,cy);drawParticles(cx,cy);
 const g=ctx.createRadialGradient(canvas.width/2,canvas.height/2,130,canvas.width/2,canvas.height/2,560);g.addColorStop(0,"#0000");g.addColorStop(1,"#07100c55");ctx.fillStyle=g;ctx.fillRect(0,0,canvas.width,canvas.height);
 if(paused&&running){ctx.fillStyle="#07100bcc";ctx.fillRect(0,0,960,600);ctx.fillStyle="#edf3e7";ctx.textAlign="center";ctx.font="800 38px system-ui";ctx.fillText("PAUSED",480,300)}
}
function moveEntity(obj,dx,dy,r){
 if(dx&&!blocked(obj.x+dx,obj.y,r))obj.x+=dx;
 if(dy&&!blocked(obj.x,obj.y+dy,r))obj.y+=dy;
}
function update(dt){
 time+=dt;if(toastTimer>0){toastTimer-=dt;if(toastTimer<=0)toastEl.classList.remove("show")}
 if(!running||paused||won)return;
 const up=keys.has("ArrowUp")||keys.has("KeyW")||touchKeys.has("ArrowUp"),down=keys.has("ArrowDown")||keys.has("KeyS")||touchKeys.has("ArrowDown");
 const left=keys.has("ArrowLeft")||keys.has("KeyA")||touchKeys.has("ArrowLeft"),right=keys.has("ArrowRight")||keys.has("KeyD")||touchKeys.has("ArrowRight");
 let dx=(right?1:0)-(left?1:0),dy=(down?1:0)-(up?1:0),len=Math.hypot(dx,dy)||1;dx/=len;dy/=len;
 if(dx||dy){player.face={x:dx,y:dy};moveEntity(player,dx*player.speed*dt,dy*player.speed*dt,player.r)}
 player.attack=Math.max(0,player.attack-dt);player.invuln=Math.max(0,player.invuln-dt);
 for(const e of enemies)if(e.hp>0){const vx=player.x-e.x,vy=player.y-e.y,d=Math.hypot(vx,vy);
  if(d<260&&d>1){const speed=d<55?28:62;moveEntity(e,vx/d*speed*dt,vy/d*speed*dt,12)}
  if(d<player.r+14&&player.invuln<=0){player.hp--;player.invuln=1.1;shake=.18;hudUpdate();toast("A realm warden struck you");if(player.hp<=0)endGame(false)}
 }
 for(const r of relics)if(!r.got&&Math.hypot(player.x-r.x,player.y-r.y)<26){r.got=true;score++;hudUpdate();burst(r.x,r.y,"#d8f3a5");toast("Matter relic recovered · "+score+"/8")}
 if(keys.has("Space")&&!keys.has("_spaceLock")){keys.add("_spaceLock");attack()}
 if(!keys.has("Space"))keys.delete("_spaceLock");
 for(const p of particles){p.x+=p.vx*dt;p.y+=p.vy*dt;p.life-=dt} particles=particles.filter(p=>p.life>0);
}
function attack(){
 player.attack=.22;let hit=false;
 for(const e of enemies)if(e.hp>0){const vx=e.x-player.x,vy=e.y-player.y,d=Math.hypot(vx,vy),dot=(vx*player.face.x+vy*player.face.y)/(d||1);
 if(d<67&&dot>.05){e.hp--;burst(e.x,e.y,"#f5a17b");hit=true;if(e.hp<=0)score+=0}}
 if(hit)toast("Strike connected");
}
function burst(x,y,color){for(let i=0;i<12;i++){const a=i*Math.PI/6,s=35+rand(i,x)*65;particles.push({x,y,vx:Math.cos(a)*s,vy:Math.sin(a)*s,life:.45,max:.45,color})}}
function hudUpdate(){hud.hearts.textContent=Array.from({length:5},(_,i)=>i<player.hp?"♥":"·").join(" ");hud.relics.textContent=score+" / 8"}
function toast(message){toastEl.textContent=message;toastEl.classList.add("show");toastTimer=2.3}
function interact(){const d=Math.hypot(player.x-29.5*T,player.y-11.5*T);if(d<90){if(score===8)endGame(true);else toast("The World Heart needs "+(8-score)+" more relics")}else toast("Nothing nearby answers")}
function endGame(win){won=win;running=false;overlay.classList.remove("hidden");const card=overlay.querySelector(".title-card");card.innerHTML=win?'<div class="eyebrow">WORLD RESTORED</div><h2>MATTER<br><em>REMEMBERS.</em></h2><p>You recovered all eight relics and awakened the World Heart.</p><button id="startBtn" class="primary-btn">PLAY AGAIN</button><small>THE REALMS WILL BE WAITING</small>':'<div class="eyebrow">THE REALMS FALL SILENT</div><h2>TRY<br><em>AGAIN.</em></h2><p>Your journey ended before the World Heart could be restored.</p><button id="startBtn" class="primary-btn">RETRY THE REALMS</button><small>WASD / ARROWS TO MOVE · SPACE TO STRIKE</small>';document.getElementById("startBtn").addEventListener("click",resetGame)}
function resetGame(){player.x=2.5*T;player.y=11.5*T;player.hp=5;player.attack=0;player.invuln=0;score=0;won=false;paused=false;particles=[];for(const r of relics)r.got=false;for(const e of enemies)e.hp=2;enemies[3].hp=3;buildWorld();hudUpdate();overlay.classList.add("hidden");running=true;last=performance.now()}
function togglePause(){if(!running)return;paused=!paused;document.getElementById("pauseBtn").textContent=paused?"RESUME":"PAUSE"}
function loop(now){const dt=Math.min(.04,(now-last)/1000||0);last=now;update(dt);draw();requestAnimationFrame(loop)}
document.addEventListener("keydown",e=>{if(["ArrowUp","ArrowDown","ArrowLeft","ArrowRight","Space"].includes(e.code))e.preventDefault();keys.add(e.code);if(e.code==="KeyP"&&!e.repeat)togglePause();if(e.code==="KeyE"&&!e.repeat)interact()});
document.addEventListener("keyup",e=>keys.delete(e.code));
document.querySelectorAll("[data-key]").forEach(b=>{const k=b.dataset.key;b.addEventListener("pointerdown",e=>{e.preventDefault();touchKeys.add(k);if(k==="Space")attack()});for(const ev of ["pointerup","pointercancel","pointerleave"])b.addEventListener(ev,()=>touchKeys.delete(k))});
document.getElementById("pauseBtn").addEventListener("click",togglePause);
document.getElementById("startBtn").addEventListener("click",resetGame);
buildWorld();loadTextures();hudUpdate();requestAnimationFrame(loop);
})();