function raisedAttack(note,curve){
  const sound=curve.slice(1,9).find(m=>m!=null&&Math.abs(m-note.midi)<=4);
  return sound??(note.midi+(note.prebend||0)/100);
}

// MIDI format 0 at 120 BPM and 500 ticks per quarter gives millisecond timing.
function expressiveMidi(data){
  const events=[[0,255,81,3,7,161,32]];
  const spans=Array(6).fill(4);
  for(const n of data.notes)if(n.slide)spans[n.string-1]=12;
  for(let channel=0;channel<6;channel++){
    events.push([0,192+channel,25]);
    for(const [cc,value] of [[101,0],[100,0],[6,spans[channel]],[38,0],[101,127],[100,127]]){
      events.push([0,176+channel,cc,value]);
    }
  }
  for(const note of data.notes){
    const channel=note.string-1,first=Math.round(note.t/data.hop);
    const start=Math.round(1000*note.t);
    function wheel(tick,m){
      const bend=clamp(Math.round(8192+(m-note.midi)*8192/spans[channel]),0,16383);
      events.push([tick,224+channel,bend&127,bend>>7]);
    }
    if(note.prebend)wheel(start,raisedAttack(note,note.curve));
    events.push([start,144+channel,note.midi,note.velocity??92]);
    for(let i=2;i<note.curve.length-1;i++){
      const m=note.curve[i];
      if(m==null||Math.abs(m-note.midi)>(note.slide?12:4))continue;
      wheel(Math.round((first+i)*data.hop*1000),m);
    }
    const end=Math.round(1000*note.end);
    events.push([end,128+channel,note.midi,0],[end,224+channel,0,64]);
  }
  // Sorting by tick alone keeps a string's note-off before its next note-on.
  events.sort((a,b)=>a[0]-b[0]);
  const bytes=[77,84,104,100,0,0,0,6,0,0,0,1,1,244,77,84,114,107,0,0,0,0];
  let previous=0;
  for(const [tick,...message] of events){
    let delta=tick-previous;
    const encoded=[delta&127];
    while((delta>>>=7)>0)encoded.unshift(128|(delta&127));
    bytes.push(...encoded,...message);
    previous=tick;
  }
  bytes.push(0,255,47,0);
  const size=bytes.length-22;
  for(let i=0;i<4;i++)bytes[21-i]=(size>>>(i*8))&255;
  let binary="";
  for(let i=0;i<bytes.length;i+=16384)binary+=String.fromCharCode(...bytes.slice(i,i+16384));
  return btoa(binary);
}
