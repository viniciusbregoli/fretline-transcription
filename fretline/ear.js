const ear=$("ear");
let listening=null;

function earPairs(){
  return song.ear??song.partner?.ear;
}

function earActions(){
  const item=listening.deck[listening.at],answered=item.choice!=null;
  const label=item.pair.start<item.pair.end?"bend":"pre-bend release";
  const actions=[
    ["Space","Replay the mystery take",()=>earPlay(item.answer),"earReplay"],
    ["H","Toggle half speed",earSpeed,"earSlow"],
    ["B",(answered?"Hear the ":"Choose the ")+label,()=>earAnswer(0),"earBend"],
    ["S",answered?"Hear the slide":"Choose the slide",()=>earAnswer(1),"earSlide"],
    ["Esc","Return to the tab",closeEar,"earClose"]
  ];
  if(answered){
    if(listening.at+1<listening.deck.length)actions.push(["N","Next take",earAdvance,"earNext"]);
    else{
      actions.push(["N","New round",()=>earRound(),"earNext"]);
      if(listening.deck.some(t=>t.answer!==t.choice)){
        actions.push(["M","Retry the missed takes",()=>earRound(true),"earMisses"]);
      }
    }
  }
  return actions;
}

function openEar(){
  if(ear.open||!earPairs())return;
  stopAudition();
  audio.pause();
  const focus=document.activeElement===document.body?$("tryLesson"):document.activeElement;
  $("earSlow").setAttribute("aria-pressed","false");
  listening={focus,speed:1,media:new Audio(),urls:new Map(),source:exampleWave(song.audio)};
  ear.showModal();
  earRound();
}

function closeEar(){
  if(!listening)return;
  const {focus,media,urls,animation}=listening;
  listening=null;
  cancelAnimationFrame(animation);
  media.pause();
  for(const url of urls.values())URL.revokeObjectURL(url);
  ear.close();
  (focus?.isConnected?focus:$("tryLesson")).focus({preventScroll:true});
}

function earRound(misses=false){
  const deck=misses?listening.deck.filter(t=>t.answer!==t.choice).map(({answer,pair})=>({answer,pair})):
    earPairs().flatMap(pair=>pair.voices.map((_,answer)=>({pair,answer})));
  for(let i=deck.length-1;i>0;i--){
    const j=Math.floor(Math.random()*(i+1));
    [deck[i],deck[j]]=[deck[j],deck[i]];
  }
  listening.deck=deck;
  listening.at=-1;
  earAdvance();
}

function earAdvance(){
  const {deck}=listening;
  const item=deck[++listening.at];
  earShow();
  $("earReplay").focus({preventScroll:true});
  earPlay(item.answer);
}

function earShow(){
  const {deck,at}=listening,item=deck[at],{pair,answer,choice}=item;
  const answered=choice!=null,finished=answered&&at+1===deck.length;
  const score=deck.filter(t=>t.choice===t.answer).length;
  $("earScore").textContent=finished?score+" of "+deck.length+" correct":"Take "+(at+1)+"/"+deck.length+" · "+score+" correct";
  $("earSteps").replaceChildren(...deck.map((t,i)=>{
    const step=document.createElement("span");
    step.className=t.choice==null?(i===at?"here":""):t.choice===t.answer?"hit":"miss";
    return step;
  }));
  const up=pair.start<pair.end,bend=up?"Bend":"Release";
  const motion=answer?"Slide":up?bend:"Pre-bend release";
  const start=pair.start-openStrings[pair.string-1],end=pair.end-openStrings[pair.string-1];
  const action=answer?"Slide from fret "+start+" to "+end+".":
    up?"Bend at fret "+start+" to the pitch of fret "+end+".":
    "Raise fret "+end+" to the pitch of fret "+start+" before picking. Release to "+end+".";
  const title=answered?(choice===answer?"Correct · "+motion:"It was a "+motion.toLowerCase()):bend+" or slide?";
  $("earTitle").textContent=title;
  $("earHint").textContent=answered?nameOf(pair.start)+" to "+nameOf(pair.end)+" · "+(pair.string===1?"High E":"B string")+" · "+action+
    " Compare both takes below.":"One pluck, "+nameOf(pair.start)+" to "+nameOf(pair.end)+". Did the finger stay on one fret or move along the neck?";
  $("earPlot").setAttribute("aria-label",answered?"Pitch by time. The mystery take is mint, the other take is gold.":"Recording playback");
  $("earBend").firstElementChild.textContent=bend;
  for(const [i,button] of [$("earBend"),$("earSlide")].entries()){
    button.className=answered?(answer===i?"answer":"other"):"";
    button.removeAttribute("aria-pressed");
  }
  $("earNext").hidden=!answered;
  $("earNext").firstElementChild.textContent=finished?"New round":"Next";
  $("earMisses").hidden=!finished||score===deck.length;
  for(const [,,action,id] of earActions())$(id).onclick=action;
}

function earAnswer(choice){
  const item=listening.deck[listening.at];
  if(item.choice!=null){earPlay(choice);return}
  item.choice=choice;
  earShow();
  $("earNext").focus({preventScroll:true});
  earPlay(item.answer);
}

function earSpeed(){
  listening.speed=listening.speed===1?.5:1;
  $("earSlow").setAttribute("aria-pressed",listening.speed===.5);
  earPlay(listening.deck[listening.at].answer);
}

function earPlay(index){
  const state=listening,{media,source,urls,at,deck}=state;
  const item=deck[at],voice=item.pair.voices[index];
  if(!voice.audio&&!urls.has(voice)){
    const samples=source.samples.slice(voice.offset,voice.offset+voice.length);
    urls.set(voice,URL.createObjectURL(playbackWave({samples,rate:source.rate},false)));
  }
  media.pause();
  cancelAnimationFrame(state.animation);
  state.playing=index;
  media.src=voice.audio??urls.get(voice);
  media.playbackRate=state.speed;
  const active=()=>listening===state&&media.onended===tick;
  function tick(){
    if(!active())return;
    if(item.choice!=null){
      $("earBend").setAttribute("aria-pressed",!media.paused&&index===0);
      $("earSlide").setAttribute("aria-pressed",!media.paused&&index===1);
    }
    earPlot();
    if(!media.paused)state.animation=requestAnimationFrame(tick);
  }
  media.onended=tick;
  media.play().then(tick).catch(error=>{
    if(active()&&error.name!=="AbortError")$("earHint").textContent="Playback failed. Try replaying in a browser.";
  });
  earPlot();
}

function earPlot(){
  const {deck,at,media,playing}=listening;
  const {pair,answer,choice}=deck[at],t=media.currentTime;
  const {w,h,line,label,dot}=canvas("earPlot");
  const low=Math.min(pair.start,pair.end),high=Math.max(pair.start,pair.end);
  const length=Math.max(...pair.voices.map(v=>v.curve.length));
  const x=k=>44+k*(w-60)/length;
  if(choice==null){
    // Conceal pitch and waveform until the listener commits to an answer.
    const still=media.paused||matchMedia("(prefers-reduced-motion: reduce)").matches;
    for(let i=0;i<6;i++){
      const center=h/2+(i-2.5)*h/9;
      const active=i===pair.string-1;
      const amp=active&&!still?.07*h*Math.exp(-1.9*t):0;
      const y=u=>center+amp*Math.sin(u*Math.PI)*Math.cos(t*26+u*3*Math.PI);
      for(let k=0;k<80;k++)line(24+(w-48)*k/80,y(k/80),24+(w-48)*(k+1)/80,y((k+1)/80),active?mint:grid,1+i*.22);
    }
    return;
  }
  const y=m=>h-38-(m-low)*(h-72)/(high-low);
  for(let m=low;m<=high;m++){
    line(42,y(m),w-16,y(m),grid);
    label(nameOf(m),31,y(m),dim,11,400,"right");
  }
  for(let k=0;k<=length-6;k+=w<410?50:25)label((k/100).toFixed(2)+"s",x(k),h-14,dim,10);
  for(const i of [1-playing,playing]){
    const curve=pair.voices[i].curve,color=answer===i?mint:gold;
    for(let k=1;k<curve.length;k++)if(curve[k]!=null&&curve[k-1]!=null){
      line(x(k-1),y(curve[k-1]),x(k),y(curve[k]),color,playing===i?2.5:1.3);
    }
    if(i===playing&&!media.paused){
      const k=Math.min(Math.round(t*100),curve.length-1);
      line(x(k),12,x(k),h-30,dim);
      if(curve[k]!=null)dot(x(k),y(curve[k]),4,color);
    }
  }
}

ear.oncancel=e=>{e.preventDefault();closeEar()};
ear.onkeydown=e=>{
  if(e.key==="?"||((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==="k")){
    e.preventDefault();e.stopPropagation();$("shortcuts").click();return;
  }
  if(e.metaKey||e.ctrlKey||e.altKey)return;
  const key=e.key===" "?"Space":e.key;
  const action=earActions().find(a=>a[0].toLowerCase()===key.toLowerCase());
  if(action){e.preventDefault();if(!e.repeat)action[2]()}
};
window.addEventListener("resize",()=>{if(ear.open)earPlot()});
window.addEventListener("pagehide",closeEar);
