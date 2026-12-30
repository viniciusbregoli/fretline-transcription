const openStrings=[64,59,55,50,45,40];
const positionsOnNeck=[];
let initialNotes=baseline(notes);
let undoStack=[],redoStack=[];
const takeHistory=new WeakMap();
let editing=false, shown=-1;

function alternatives(midi){
  return openStrings.map((pitch,i)=>({string:i+1,fret:midi-pitch}))
    .filter(pos=>pos.fret>=0&&pos.fret<=22);
}

function motionConflict(fret,{slide,prebend}){
  if(slide&&(!fret||fret+slide<1||fret+slide>22))return "Keep both ends of the slide between frets 1 and 22.";
  if(prebend&&!fret)return "Choose a fretted position to pre-bend the string.";
  return "";
}

function changeSet(index,string){
  const from=notes[index];
  if(motionConflict(from.midi-openStrings[string-1],from))return [];
  const changes=[{index,before:from.string,after:string}];
  if(!independent||from.string===string)return changes;
  // Reassign a chord tone only when both strings remain playable throughout.
  const overlaps=(n,m)=>n.t<m.end&&m.t<n.end;
  for(let i=0;i<notes.length;i++){
    const other=notes[i];
    if(other.string!==string||!overlaps(from,other))continue;
    const fret=other.midi-openStrings[from.string-1];
    if(fret<0||fret>22||motionConflict(fret,other))return [];
    if(notes.some(n=>n!==from&&n.string===from.string&&overlaps(n,other)))return [];
    changes.push({index:i,before:string,after:from.string});
  }
  return changes;
}

function baseline(list){
  // A note can cross another pick in time. Its position in the array is temporary.
  return new Map(list.map(n=>[n,{...n}]));
}

function editCount(list,original){
  let count=original.size;
  for(const n of list){
    const old=original.get(n);
    if(!old)count++;
    else if(n.string===old.string&&n.midi===old.midi&&n.t===old.t&&n.end===old.end&&n.curve===old.curve)count--;
  }
  return count;
}

function updateEdits(){
  const count=editCount(notes,initialNotes);
  $("changes").textContent=count?count+(count===1?" edit":" edits"):"";
  $("undo").disabled=!undoStack.length;
  $("redo").disabled=!redoStack.length;
  if(song.reference){
    $("jump").disabled=notes.every((n,i)=>song.reference[i]?.string===n.string);
    if(song.versions){
      const matched=song.reference.filter(Boolean).length;
      const agree=notes.filter((n,i)=>song.reference[i]?.string===n.string).length;
      const source=song.referenceName||"pickup";
      $("positionScore").textContent="Same string as "+source+" on "+agree+" of "+matched+" pitch matches";
    }
  }
}

function hasEdits(){
  const companion=song.partner?.notes,other=takeHistory.get(companion);
  return Boolean(gridEdited(notes)||gridEdited(companion)||editCount(notes,initialNotes)||
    other&&editCount(companion,other.initialNotes));
}

function setEditing(open){
  editing=open;
  $("positions").hidden=!open;
  $("neck").classList.toggle("editing",open);
  $("edit").setAttribute("aria-pressed",open);
  $("edit").firstChild.textContent=open?"Done ":"Edit string ";
  if(open){
    audio.pause();
    if(current(audio.currentTime)<0)selectNote(Math.max(0,latest(audio.currentTime)));
  }
  draw();
  if(open){
    $("strings").querySelector('[aria-pressed="true"]')?.focus();
    $("neck").scrollIntoView({block:"nearest"});
  }else $("edit").focus({preventScroll:true});
}

function showPositions(index){
  const note=notes[index];
  if(shown!==index){
    const hadFocus=$("strings").contains(document.activeElement);
    shown=index;
    $("strings").replaceChildren();
    $("choose").textContent=note?"Play "+nameOf(note.midi)+" on":"Choose a note first";
    if(!note)return;
    for(const pos of alternatives(note.midi)){
      const button=document.createElement("button");
      button.dataset.string=pos.string;
      button.textContent=pos.string+" · "+tuning[pos.string-1]+" / fret "+pos.fret;
      const slide=note.slide?" to "+(pos.fret+note.slide):"";
      button.append(slide);
      button.setAttribute("aria-label","String "+pos.string+", fret "+pos.fret+slide);
      const changes=changeSet(index,pos.string);
      button.disabled=!changes.length;
      if(changes.length>1)button.append(" · swap");
      if(song.reference?.[index]?.string===pos.string){
        button.classList.add("reference");
        button.title=(song.referenceName||"GuitarSet")+" position";
      }
      button.onclick=()=>chooseString(pos.string);
      $("strings").append(button);
      if(hadFocus&&note.string===pos.string)button.focus({preventScroll:true});
    }
  }
  for(const button of $("strings").children){
    button.setAttribute("aria-pressed",Number(button.dataset.string)===note.string);
  }
}

function matchPositions(){
  if(!song.anchors)return;
  const byPitch=new Map();
  for(const [time,midi,string] of song.anchors){
    if(!byPitch.has(midi))byPitch.set(midi,[]);
    byPitch.get(midi).push({time,string});
  }
  song.reference=notes.map(n=>{
    const candidates=byPitch.get(n.midi);
    const index=candidates?.findIndex(p=>Math.abs(p.time-n.t)<=.050000001);
    if(index==null||index<0)return null;
    const [{string}]=candidates.splice(index,1);
    return {string,fret:n.midi-openStrings[string-1]};
  });
}

function placeNote(change,undo){
  const {note,before,after}=change;
  const [remove,place]=undo?[after,before]:[before,after];
  if(remove)notes.splice(remove.index,1);
  if(place){
    for(const key of Object.keys(note))delete note[key];
    Object.assign(note,place.value);
    notes.splice(place.index,0,note);
  }
  if(change.cut){
    if(undo){
      song.cuts.pop();
      if(!song.cuts.length)delete song.cuts;
    }else (song.cuts??=[]).push(change.cut);
  }
  last=notes.length-1;
  selected=-1;
  matchPositions();
  return place?.index??Math.min(remove.index,last);
}

function applyEdit(changes,undo=false){
  const pitchChange=changes[0].pitch||changes[0].note;
  let focusIndex;
  for(const change of changes){
    if(change.note){
      focusIndex=placeNote(change,undo);
      continue;
    }
    const note=notes[change.index];
    const value=undo?change.before:change.after;
    if(change.pitch){
      Object.assign(note,value);
      if(!value.measured)delete note.measured;
      if(value.depth==null)delete note.depth;
      if(!value.slide)delete note.slide;
      if(!value.prebend)delete note.prebend;
    }else{
      note.string=value;
      note.fret=note.midi-openStrings[note.string-1];
    }
  }
  if(independent)song.midi=expressiveMidi(song);
  shown=-1;
  if(pitchChange||song.pairs&&song.cue){
    const index=song.cue?.strings.indexOf(soloString);
    configureRecording();
    if(index>=0)soloString=song.cue?.strings[index]??null;
  }else if(sheet.open)loadSheet();
  if(pitchChange||useSamples||soloString||song.cue)clearRenderedTab();
  updateEdits();
  if(focusIndex!=null)selectNote(focusIndex);
  else draw();
  if(editing)$("strings").querySelector('[aria-pressed="true"]')?.focus({preventScroll:true});
}

function chooseString(string){
  const index=current(audio.currentTime),note=notes[index];
  if(!note||note.string===string)return;
  if(!alternatives(note.midi).some(pos=>pos.string===string)){
    $("status").textContent=nameOf(note.midi)+" is out of range on string "+string+".";
    return;
  }
  const changes=changeSet(index,string);
  if(!changes.length){
    $("status").textContent=motionConflict(note.midi-openStrings[string-1],note)||
      "String "+string+" is occupied and the notes cannot swap.";
    return;
  }
  $("status").textContent=changes.length>1?"Swapped the overlapping notes.":"";
  undoStack.push(changes);
  redoStack.length=0;
  applyEdit(changes);
}

function moveHistory(forward){
  const edit=(forward?redoStack:undoStack).pop();
  if(!edit)return;
  (forward?undoStack:redoStack).push(edit);
  audio.pause();
  if(!edit[0].note)selectNote(edit[0].index);
  applyEdit(edit,!forward);
}

$("neck").onclick=e=>{
  if(!editing)return;
  const box=$("neck").getBoundingClientRect();
  const x=e.clientX-box.left,y=e.clientY-box.top;
  const hit=positionsOnNeck.find(p=>Math.hypot(p.u-x,p.v-y)<=14);
  if(hit)chooseString(hit.string);
};

function saveCopy(){
  // The copy should start paused with empty history, whatever the live controls show.
  const data=shell.querySelector("#recording");
  data.textContent="const song="+JSON.stringify(song).replaceAll("<","\\u003c")+";";
  const blob=new Blob(["<!doctype html>\n",shell.outerHTML],{type:"text/html"});
  data.textContent="";
  const url=URL.createObjectURL(blob);
  download("html",url);
  setTimeout(()=>URL.revokeObjectURL(url),30000);
}
