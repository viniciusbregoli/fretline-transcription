if($("libraryData")){
  // The template for Cmd+S must never carry another recording, even when
  // saving the first study before opening the library.
  shell.querySelector("#libraryData").remove();
  shell.querySelector("#library").remove();
  const {first,acoustic,pieces}=JSON.parse($("libraryData").textContent);
  $("libraryData").remove();
  const electric=studioModel,menu=$("library"),choices=$("libraryChoices");
  let active={lesson:first},focus;
  pieces.unshift(active);
  const lessons={
    vibrato:["Pitch transfer","Borrow vibrato","Preview the study’s vibrato on the opening bend. Press 1 or 2 to compare, Enter to keep it.",borrow],
    unison:["Two ringing strings","Loop the bend","Hear the strings separately with 4 and 5. Press 1 to return to the recording.",()=>{cueBend();play()}],
    position:["Two transcriptions","Switch model","Press H to pluck the current fret. R switches tabs at the same instant.",switchPart],
    strings:["Bend or slide","Switch tab","Compare the two climbs, then the two descents. R changes the string estimate without moving the playhead.",switchPart],
    duet:["Solo with rhythm","Play both parts","Follow the solo over the rhythm guitar. R changes which tab you read.",playBoth],
    backing:["Rhythm with solo","Play both parts","Read the chords with the solo playing. Press 4 to hear the other part alone.",playBoth]
  };

  function playBoth(){
    mix="both";
    refreshAudio(audio.currentTime,true);
  }

  async function borrow(){
    const [first,donor]=active.phrase;
    openShape(notes.indexOf(first));
    const editor=shaping;
    if(!editor)return;
    shapeSource({midi:donor.midi,...(donor.measured||donor)},"Study vibrato");
    if(!editor.cycle){closeShape();return}
    shapeControls(true);
    if(!editor.take)await toggleTakeSound(editor);
    if(shaping===editor)playShape(true);
  }

  async function compareBend(){
    const [first]=active.phrase;
    if(!takeSound)await toggleTakeSound();
    if(!takeSound||!notes.includes(first))return;
    selectMode("curve");
    a=Math.max(0,first.t-.08);b=Math.min(duration,first.end+.08);
    setLoop(true);seek(a);play();
  }

  function instrument(model){
    const profile=studioModel.profile;
    studioModel=model;
    setProfile(profile);
    $("inputGuitar").firstElementChild.textContent=model===electric?"Electric guitar":"Acoustic guitar";
  }
  $("inputGuitar").hidden=false;
  $("inputGuitar").onclick=()=>instrument(studioModel===electric?acoustic:electric);
  importer.addEventListener("keydown",e=>{
    if(e.key.toLowerCase()!=="a"||e.metaKey||e.ctrlKey||e.altKey||$("leadChoice").hidden)return;
    e.preventDefault();
    if(!e.repeat)$("inputGuitar").click();
  });
  instrument(electric);

  function configure(){
    $("libraryOpen").hidden=false;
    commands.push(["/","Switch study or local take",show,"libraryOpen"]);
    const lesson=lessons[active.lesson];
    $("lesson").hidden=!lesson||active.lesson==="unison"&&!song.cue;
    if(active.lesson==="vibrato"){
      // Keep the original source and destination across additions, moves and undo.
      const [first,donor]=active.phrase??=notes.slice(0,2);
      $("lesson").hidden=!notes.includes(first)||!notes.includes(donor)||!canShape(first)||
        !vibratoCycle(donor.measured||donor);
    }
    if($("lesson").hidden)return;
    let [,label,hint,action]=lesson;
    if(active.lesson==="vibrato"&&active.phrase[0].vibrato){
      label="Loop the edit";action=compareBend;
      hint="Loop the edited bend. Compare the original with 1 and your edit with 3.";
    }
    $("tryLesson").firstElementChild.textContent=label;
    $("listenFor").textContent=hint;
    commands.push(["0",label,action,"tryLesson"]);
  }

  function select(piece){
    if(menu.open)close();
    if(piece===active)return;
    rememberEdits();
    active.edited=hasEdits();
    active.data={...song};
    active.view={time:audio.currentTime,speed,a,b,looping,mode,mix,soloString,centsView,selected,
                 take:takeSound?takeAudio:null};
    active=piece;
    const model=piece.model??(["backing","duet"].includes(piece.lesson)?acoustic:electric);
    instrument(model);
    loadRecording(piece.data,false,piece.view);
    if(!piece.view&&song.cue&&song.versions)cueBend();
    delete piece.data;
    delete piece.view;
  }

  function add(data){
    const piece={data,model:studioModel};
    pieces.push(piece);
    select(piece);
  }

  function waveformIcon(peaks){
    const ns="http://www.w3.org/2000/svg",svg=document.createElementNS(ns,"svg");
    svg.setAttribute("aria-hidden","true");
    svg.setAttribute("viewBox","0 0 75 40");
    const high=Math.max(...peaks)||1,path=document.createElementNS(ns,"path");
    let d="";
    for(let i=0;i<25;i++){
      const group=peaks.slice(Math.floor(i*peaks.length/25),Math.ceil((i+1)*peaks.length/25));
      const y=Math.max(1,Math.round(17*Math.max(...group)/high));
      d+="M"+(i*3+1)+" "+(20-y)+"v"+(2*y);
    }
    path.setAttribute("d",d);
    svg.append(path);
    return svg;
  }
  function actions(){
    return pieces.map((piece,i)=>[i<9?String(i+1):"",(active===piece?song:piece.data).title,()=>select(piece)]);
  }
  function show(){
    stopAudition();audio.pause();
    focus=document.activeElement===document.body?$("libraryOpen"):document.activeElement;
    choices.replaceChildren();
    actions().forEach(([key,title,action],i)=>{
      const piece=pieces[i],current=piece===active,data=current?song:piece.data;
      const button=document.createElement("button"),shortcut=document.createElement("kbd");
      const text=document.createElement("span"),name=document.createElement("strong");
      const description=document.createElement("small"),time=document.createElement("time");
      if(current)button.setAttribute("aria-current","true");
      if(!piece.lesson)button.dataset.local="";
      shortcut.textContent=key;
      name.textContent=title;
      description.textContent=(lessons[piece.lesson]?.[0]||"Local take")+
        ((current?hasEdits():piece.edited)?" · Edited":"");
      time.textContent=clock(data.duration);
      text.append(name,description);
      button.append(shortcut,text,waveformIcon(data.peaks),time);
      button.onclick=action;
      choices.append(button);
    });
    menu.showModal();
    choices.firstElementChild.focus();
  }
  function close(){
    menu.close();
    (focus?.isConnected&&!focus.closest("[hidden]")?focus:$("libraryOpen")).focus({preventScroll:true});
  }
  $("libraryClose").onclick=close;
  menu.oncancel=e=>{e.preventDefault();close()};
  menu.onkeydown=e=>{
    if(e.key==="?"||((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==="k")){
      e.preventDefault();e.stopPropagation();$("shortcuts").click();return;
    }
    if(e.metaKey||e.ctrlKey||e.altKey)return;
    const step=({j:-1,k:1,arrowup:-1,arrowdown:1})[e.key.toLowerCase()];
    if(step){
      e.preventDefault();
      const index=Array.from(choices.children).indexOf(document.activeElement);
      choices.children[clamp(index+step,0,pieces.length-1)].focus();
    }else if(/^[1-9]$/.test(e.key)){
      e.preventDefault();e.stopPropagation();choices.children[Number(e.key)-1]?.click();
    }
  };
  library={add,configure,actions,get open(){return menu.open}};
}
