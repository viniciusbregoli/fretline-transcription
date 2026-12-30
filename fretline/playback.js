const bank=JSON.parse($("soundbank").textContent);
let useSamples=Boolean(bank),plucks=null,previewNote=null,soloString=null;

function electricNote(samples,rate,start,stop,n,curve,span,initial=n.midi){
  if(!plucks)plucks=new Int16Array(Uint8Array.from(atob(bank.waves),c=>c.charCodeAt(0)).buffer);
  const {attack,period}=bank;
  const base=((6-n.string)*bank.frets+n.fret)*(attack+period);
  const stride=bank.rate/rate;
  const cycleStep=period*hz(n.midi)/bank.rate;
  const decay=1.4/Math.max(.7,(stop-start)/rate-attack/bank.rate);
  let position=0,ratio=2**((initial-n.midi)/12);
  // Interpolate playback speed between consecutive pitch measurements. The
  // integrated position keeps the phase continuous during a bend or release.
  for(let frame=0,k=start;k<stop;frame++){
    const until=Math.min(stop,start+Math.round((frame+1)*hop*rate));
    let next=ratio;
    if(curve){
      const pitch=curve[frame+1];
      if(pitch!=null&&Math.abs(pitch-n.midi)<=span)next=2**((pitch-n.midi)/12);
    }
    const change=(next-ratio)/(until-k);
    for(;k<until;k++){
      let at=position,gain=Math.min(1,(stop-k)*75/rate);
      if(position>=attack){
        at=attack+(position-attack)*cycleStep%period;
        gain*=Math.exp(-decay*(position-attack)/bank.rate);
      }
      const left=Math.floor(at),fraction=at-left;
      const right=left+1===attack+period?attack:left+1;
      samples[k]+=gain*((1-fraction)*plucks[base+left]+fraction*plucks[base+right])/32768;
      position+=stride*ratio;
      ratio+=change;
    }
  }
}

function followLevel(samples,rate,start,stop,levels){
  const measured=noteLevels(samples,rate,start,stop,levels.length);
  // Bound the gain on nearly silent tails. A short interpolation avoids a
  // step in the waveform at each 10 ms control point.
  const scale=useSamples?.13:.64;
  const gains=measured.map((v,i)=>Math.min(6,scale*levels[i]/1000/Math.max(v,.0001)));
  for(let k=start;k<stop;k++){
    const at=Math.min(gains.length-1,(k-start)*100/rate);
    const j=Math.floor(at),f=at-j;
    samples[k]*=(1-f)*gains[j]+f*(gains[j+1]??gains[j]);
  }
}

// The two takes share a pluck envelope so only intonation changes.
function synthesize(expressive,only=null,string=null,preview=null){
  const from=only===null?0:notes[only].t,until=only===null?duration:end(only);
  const list=only===null?notes:[notes[only]];
  return renderTab(list,from,until,expressive,string,preview);
}

function renderTab(list,from,until,expressive=true,string=null,preview=null){
  const rate=22050, count=Math.ceil((until-from)*rate),samples=new Float32Array(count);
  list.forEach((n,i)=>{
    if(string!==null&&n.string!==string)return;
    const release=n.end??list[i+1]?.t??until;
    const first=Math.round(n.t/hop);
    const curve=expressive?(preview??n.curve??pitch.slice(first,Math.round(release/hop))):null;
    const span=preview||n.slide?12:4;
    const initial=curve&&(n.prebend||preview)?raisedAttack(n,curve):n.midi;
    const start=Math.round((n.t-from)*rate),stop=Math.min(count,Math.round((release-from)*rate));
    if(useSamples){
      electricNote(samples,rate,start,stop,n,curve,span,initial);
      if(n.levels?.length)followLevel(samples,rate,start,stop,n.levels);
      return;
    }
    // Long releases and vibrato need to remain audible in both listening modes.
    const decay=Math.min(2.9,3.2/Math.max(.01,release-n.t));
    let phase=0,f=hz(initial);
    for(let k=start;k<stop;k++){
      const t=(k-start)/rate,frame=(from+k/rate)/hop;
      if(curve&&k%16===0){
        const m=curve[Math.round(frame)-first];
        if(m!=null&&Math.abs(m-n.midi)<=span)f+=.24*(hz(m)-f);
      }
      phase+=2*Math.PI*f/rate;
      const envelope=Math.min(1,t*280,(stop-k)/rate*75)*Math.exp(-decay*t);
      const overtone=(.44*Math.sin(2*phase)+.27*Math.sin(3*phase)+.1*Math.sin(5*phase))*Math.exp(-7*t);
      samples[k]+=envelope*(Math.sin(phase)+overtone);
    }
    if(n.levels?.length)followLevel(samples,rate,start,stop,n.levels);
  });
  return {samples,rate};
}

function soundLabels(){
  $("electric").firstElementChild.textContent=useSamples?"Electric":"Synth";
  $("electric").setAttribute("aria-pressed",useSamples&&!takeSound);
  $("takeSound").setAttribute("aria-pressed",takeSound);
  $("tab").textContent=takeSound?"Straight take":"Tab";
  $("curve").textContent=takeSound?"Edited take":"Tab + pitch";
  $("saveWave").firstElementChild.textContent=takeSound?(mode==="tab"?"Straight WAV":"Edited WAV"):
    soloString?"String "+soloString+" WAV":
    mode==="tab"?"Tab WAV":"Tab + pitch WAV";
  $("pluck").disabled=!useSamples;
}

function clearRenderedTab(){
  stopAudition();
  const time=audio.currentTime,playing=!audio.paused;
  for(const [key,url] of sources){
    if(key.startsWith("original"))continue;
    URL.revokeObjectURL(url);
    sources.delete(key);
  }
  if(mode!=="original"&&mix!=="other")refreshAudio(time,playing);
}

function switchSound(){
  takeRequest++;
  if(takeSound)takeSound=false;
  else useSamples=!useSamples;
  soundLabels();
  clearRenderedTab();
}

function stopAudition(){
  if(!previewNote)return;
  previewNote.pause();
  URL.revokeObjectURL(previewNote.src);
  previewNote=null;
  $("pluck").setAttribute("aria-pressed","false");
}

function audition(){
  if(!useSamples)return;
  audio.pause();
  stopAudition();
  let i=current(audio.currentTime);
  if(i<0)i=clamp(latest(audio.currentTime)+1,0,last);
  const rate=22050,samples=new Float32Array(Math.round(.9*rate));
  electricNote(samples,rate,0,samples.length,notes[i],null);
  const sound=previewNote=new Audio(URL.createObjectURL(playbackWave({samples,rate})));
  $("pluck").setAttribute("aria-pressed","true");
  sound.onended=()=>{if(sound===previewNote)stopAudition()};
  sound.play().catch(()=>{if(sound===previewNote)stopAudition()});
}
window.addEventListener("pagehide",stopAudition);

function renderWave(){
  const samples=useSamples&&(!takeSound||notes.some(n=>n.added));
  const credit=[song.credit||song.source,samples||song.credit?bank?.credit:""].filter(Boolean).join(" · ");
  const data=takeSound?retunedTake(takeAudio,mode!=="tab"):synthesize(mode!=="tab",null,soloString);
  const url=URL.createObjectURL(playbackWave(data,!takeSound,credit));
  const file=takeSound?(mode==="tab"?"straight.wav":"edited.wav"):
    soloString?"string-"+soloString+".wav":mode==="tab"?"tab.wav":"expressive.wav";
  download(file,url);
  setTimeout(()=>URL.revokeObjectURL(url),30000);
}

function playbackWave({samples,right,rate},normalize=true,credit=""){
  const note=credit?new TextEncoder().encode(credit):null;
  const channels=right?[samples,right]:[samples],stride=2*channels.length;
  const length=stride*samples.length,extra=note?20+2*Math.ceil((note.length+1)/2):0;
  const buffer=new ArrayBuffer(44+length+extra),view=new DataView(buffer);
  function text(at,s){for(let i=0;i<s.length;i++)view.setUint8(at+i,s.charCodeAt(i))}
  function u32(at,n){view.setUint32(at,n,true)}
  function u16(at,n){view.setUint16(at,n,true)}
  text(0,"RIFF");u32(4,buffer.byteLength-8);text(8,"WAVEfmt ");u32(16,16);u16(20,1);u16(22,channels.length);
  u32(24,rate);u32(28,stride*rate);u16(32,stride);u16(34,16);text(36,"data");u32(40,length);
  if(note){
    // Keep sample credits with the rendered audio even outside the player.
    const offset=44+length;
    text(offset,"LIST");u32(offset+4,extra-8);text(offset+8,"INFOICMT");u32(offset+16,note.length+1);
    new Uint8Array(buffer,offset+20).set(note);
  }
  let gain=32768;
  if(normalize){
    let peak=1e-5;
    for(const channel of channels)for(const sample of channel)peak=Math.max(peak,Math.abs(sample));
    gain=28000/peak;
  }
  for(const [i,channel]of channels.entries()){
    for(let k=0;k<channel.length;k++)view.setInt16(44+2*i+stride*k,clamp(channel[k]*gain,-32768,32767),true);
  }
  return new Blob([buffer],{type:"audio/wav"});
}

function audioBytes(uri){
  const raw=atob(uri.slice(uri.indexOf(",")+1));
  const buffer=new Uint8Array(raw.length);
  for(let i=0;i<raw.length;i++)buffer[i]=raw.charCodeAt(i);
  return buffer;
}

// Paired examples are always mono, 16-bit PCM with the header from audio_uri.
function exampleWave(uri){
  const buffer=audioBytes(uri).buffer;
  const view=new DataView(buffer);
  const samples=new Float32Array((buffer.byteLength-44)/2);
  for(let i=0;i<samples.length;i++)samples[i]=view.getInt16(44+2*i,true)/32768;
  return {rate:view.getUint32(24,true),samples};
}

function together(target,other){
  // Render a single stream so loops and speed changes cannot drift apart.
  const mixed=new Float32Array(other.samples.length);
  function gain(samples){
    let power=0;
    for(const x of samples)power+=x*x;
    return 1/Math.max(1e-5,Math.sqrt(power/samples.length));
  }
  const front=gain(target.samples),back=.64*gain(other.samples);
  for(let i=0;i<mixed.length;i++){
    const at=i*target.rate/other.rate,k=Math.floor(at);
    const a=target.samples[k]??0,b=target.samples[k+1]??a;
    mixed[i]=front*(a+(b-a)*(at-k))+back*other.samples[i];
  }
  return {samples:mixed,rate:other.rate};
}

function playbackSource(){
  if(mix==="other")return song.partner.audio;
  if(mode==="original"&&mix==="single")return song.audio;
  const key=mode+mix+(soloString??"");
  if(!sources.has(key)){
    const active=mode==="original"?exampleWave(song.audio):
      takeSound?retunedTake(takeAudio,mode==="curve"):synthesize(mode==="curve",null,soloString);
    const rendered=mix==="both"?together(active,exampleWave(song.partner.audio)):active;
    sources.set(key,URL.createObjectURL(playbackWave(rendered,!takeSound||mix==="both")));
  }
  return sources.get(key);
}

function refreshAudio(time,playing){
  stopAudition();
  soundLabels();
  audio.pause();
  audio.src=playbackSource();
  audio.playbackRate=speed;
  audio.currentTime=clamp(time,0,duration);
  for(const id of ["original","tab","curve"])$(id).setAttribute("aria-pressed",mode===id&&mix!=="other");
  $("both").setAttribute("aria-pressed",mix==="both");
  $("backing").setAttribute("aria-pressed",mix==="other");
  if(song.cue){
    $("soloBend").setAttribute("aria-pressed",soloString===song.cue.strings[0]);
    $("soloHeld").setAttribute("aria-pressed",soloString===song.cue.strings[1]);
  }
  if(playing)play();
  draw();
}

function isolate(string){
  soloString=soloString===string?null:string;
  mode="curve";
  refreshAudio(audio.currentTime,!audio.paused);
}

function selectMode(id){
  if(mode===id&&mix!=="other"&&!soloString)return;
  soloString=null;
  mode=id;
  if(mix==="other")mix="single";
  refreshAudio(audio.currentTime,!audio.paused);
}

function selectMix(id){
  if(!song.partner)return;
  mix=mix===id?"single":id;
  refreshAudio(audio.currentTime,!audio.paused);
}
