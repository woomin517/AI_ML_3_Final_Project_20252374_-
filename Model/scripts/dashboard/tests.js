"use strict";

// 테스트 결과는 검증 탭의 실험 선택과 독립적이다. 3D 모드에서만 Viser를 공유한다.
const testTab = (() => {
  let report, clip, source='camera', mode='video', mean=false, win=0, pos=0;
  let generation=0, poseUsed=false, playing=false, raf=0, evaluating=false;
  let poseQueue=Promise.resolve();
  const frames=new Map();
  const el=key=>document.getElementById('test-'+key);
  const point=()=>clip.points[pos];
  const active=token=>token===generation && page==='test';
  const nHits=v=>v.windows.filter(w=>w.predicted===v.actual).length;
  const probText=p=>pct(Math.max(...Object.values(p)));
  function note(text) {
    el('error').hidden=!text;
    el('error').textContent=text;
  }
  function status(message) {
    el('status').hidden=!message;
    el('status').innerHTML=message?empty('test',message,'data/test_videos의 Spike, Toss, Receive 폴더를 사용합니다.'):'';
  }
  function highlight(id,attr,value){
    for (const b of el(id).querySelectorAll('button')) b.setAttribute('aria-pressed',String(b.dataset[attr]===value));
  }
  function summary(){
    const score=(name,s)=>`<div><span>${name}</span><b>${pct(s.accuracy)}</b><small>${s.correct} / ${s.total} 정답</small></div>`;
    el('summary').innerHTML=score('영상 정확도',report.video_summary)+score('구간 정확도',report.window_summary);
    el('count').textContent=report.videos.length;
    el('clips').innerHTML=report.videos.map((v,i)=>{
      const ok=v.predicted===v.actual;
      return `<button class="clip" data-index="${i}" aria-pressed="${v===clip}">
        <span class="${ok?'good':'bad'}" aria-label="${ok?'정답':'오답'}">${icon(ok?'yes':'no')}</span>
        <span class="clip-info"><b>${safe(v.name)}</b><small>예측 ${className(v.predicted)} · ${probText(v.probabilities)}</small></span>
        <span class="hits ${nHits(v)===v.windows.length?'':'bad'}">${nHits(v)} / ${v.windows.length}</span>
      </button>`;
    }).join('');
  }
  function table(){
    el('table').innerHTML=`<div class="row"><h2>구간별 예측</h2><small>구간을 선택하면 해당 장면으로 이동합니다.</small></div>
      <div class="table-wrap"><table><thead><tr><th>구간</th><th>원본 프레임</th><th>시간(초)</th><th>예측</th>
      ${report.classes.map(c=>`<th>${className(c)}</th>`).join('')}<th>판정</th></tr></thead>
      <tbody>${clip.windows.map((w,i)=>`<tr data-w="${i}"><td><button>${icon('play')} ${w.index}구간</button></td>
      <td>${w.first_frame}~${w.last_frame}</td><td>${w.start_sec.toFixed(2)}~${w.end_sec.toFixed(2)}</td>
      <td>${className(w.predicted)}</td>${report.classes.map(c=>`<td class="${c===w.predicted?'winner':''}">${pct(w.probabilities[c])}</td>`).join('')}
      <td>${w.predicted===clip.actual?'<span class="tag good">정답</span>':'<span class="tag bad">오답</span>'}</td></tr>`).join('')}</tbody></table></div>
      <p class="note">각 구간은 영상의 정답 라벨을 따릅니다. 검출된 ${report.settings.stride}장마다 시작하므로 구간이 서로 겹칠 수 있습니다. 원본 프레임 번호는 0부터 셉니다.</p>`;
  }
  function currentLabel(p,smooth=mean){
    const probs=p[smooth?'mean':'raw'];
    return probs && report.classes[probs.indexOf(Math.max(...probs))];
  }
  function options(){
    highlight('mode','mode',mode);
    for(const row of el('table').querySelectorAll('tr[data-w]'))
      row.classList.toggle('chosen',mode==='window' && Number(row.dataset.w)===win);
    const w=clip.windows[win];
    if(mode==='video'){
      const ready=clip.points.filter(p=>p.raw);
      const mismatch=ready.filter(p=>currentLabel(p,false)!==clip.actual);
      el('options').innerHTML=`<b>${clip.windows.length}개 구간의 평균 확률로 영상을 분류했습니다.</b>
        <div class="row point-summary">시점별 예측이 영상 라벨과 다른 횟수
          <button data-point class="${mismatch.length?'bad':'good'}">${mismatch.length} / ${ready.length} ${icon('arrow')}</button>
        </div>`;
    }else if(mode==='window'){
      el('options').innerHTML=`<div class="window-choices">${clip.windows.map((x,i)=>`<button data-w="${i}" aria-pressed="${win===i}">${i+1}구간</button>`).join('')}</div>
        ${w.first_frame}~${w.last_frame}번 프레임 · ${w.start_sec.toFixed(2)}~${w.end_sec.toFixed(2)}초 · 입력 ${report.settings.sequence_length}장`;
    }else{
      const matches=clip.points.map(p=>!p.raw?'wait':currentLabel(p)===clip.actual?'yes':'no');
      const first=matches.indexOf('no');
      const wrong=matches.filter(s=>s==='no').length, ready=matches.filter(s=>s!=='wait').length;
      el('options').innerHTML=`<div class="row"><div class="switches" id="test-smoothing">
        <button data-smooth="raw" aria-pressed="${!mean}">현재 예측</button><button data-smooth="mean" aria-pressed="${mean}">0.5초 평균</button></div>
        ${first>=0?`<button class="bad no-export" data-jump="${first}">첫 불일치로 이동</button>`:''}</div>
        <div class="row point-summary"><span>최근 최대 ${report.settings.sampling_seconds}초의 동작으로 예측</span><b>${ready}개 시점 중 ${wrong}개 불일치</b></div>
        <div class="test-strip" aria-hidden="true">${matches.map(s=>`<i class="${s}"></i>`).join('')}<b id="test-cursor"></b></div>
        <span class="strip-key">회색 대기 · <em class="good">초록 일치</em> · <em class="bad">빨강 불일치</em> (영상 라벨 기준)</span>`;
    }
  }
  function verdict(){
    let label, probs, compared='실제 동작', result;
    if(mode==='point'){
      const p=point(), values=p[mean?'mean':'raw'];
      compared='영상 라벨';
      label=currentLabel(p);
      probs=Object.fromEntries(report.classes.map((c,i)=>[c,values?.[i]]));
      result=label===clip.actual?'일치':'불일치';
      el('cursor').style.left=(pos+0.5)/clip.points.length*100+'%';
    }else{
      const obj=mode==='window'?clip.windows[win]:clip;
      label=obj.predicted;probs=obj.probabilities;
      result=label===clip.actual?'정답':'오답';
    }
    const state=label?(label===clip.actual?'good':'bad'):'muted';
    const confidence=label?probText(probs):'—';
    el('overlay').textContent=(mode==='point'?(mean?'0.5초 평균':'현재 예측'):mode==='window'?(win+1)+'구간':'영상 전체')+
      '  ·  '+(label?className(label)+' '+confidence:report.settings.sequence_length+'장 수집 중');
    el('verdict').innerHTML=`<div class="pair"><div><small>${compared}</small><strong>${className(clip.actual)}</strong></div>
      ${icon('arrow')}<div><small>예측 동작</small><strong class="${state}">${label?className(label):'대기'}</strong></div></div>
      <div class="row"><h3>예측 확률 ${label?`<span class="tag ${state}">${result}</span>`:''}</h3><span class="confidence">${confidence}</span></div>
      <div class="probs">${report.classes.map(c=>`<div class="prob ${c===label?'winner':''}"><span>${className(c)}</span>
        <div class="track"><span style="width:${(probs[c]||0)*100}%"></span></div><span>${pct(probs[c])}</span></div>`).join('')}</div>`;
  }

  // 원본은 브라우저의 HEVC 지원 여부에 관계없이 이 PC에서 30장씩 읽어 온다.
  function chunk(v,start){
    const key=v.key+':'+start;
    if(!frames.has(key)){
      if(frames.size>=8) frames.delete(frames.keys().next().value);
      const task=request('test-frames',{key:v.key,first:start}).catch(err=>{frames.delete(key);throw err});
      frames.set(key,task);
    }
    return frames.get(key);
  }
  async function drawCamera(frame,token){
    const first=frame-frame%30, v=clip, pending=!frames.has(v.key+':'+first);
    if(pending) el('buffer').hidden=false;
    const block=await chunk(v,first);
    if(!active(token)||point().frame!==frame||source!=='camera')return;
    const image=block.frames[frame-first];
    if(!image) throw Error('원본 프레임이 없습니다. 영상과 키포인트를 확인해 주세요.');
    el('image').src='data:image/jpeg;base64,'+image;
    el('buffer').hidden=true;
    if(first+30<=v.points.at(-1).frame) chunk(v,first+30).catch(()=>{});
  }
  const bounds=()=>mode==='window'?
    [clip.points.findIndex(p=>p.frame===clip.windows[win].first_frame),clip.points.findIndex(p=>p.frame===clip.windows[win].last_frame)]:
    [0,clip.points.length-1];
  function renderPosition(){
    const p=point(), seek=el('seek');
    seek.value=pos;
    seek.style.setProperty('--pos',100*(pos-seek.min)/Math.max(1,seek.max-seek.min)+'%');
    el('time').textContent=(p.frame/clip.fps).toFixed(2)+'초 · '+p.frame+'번';
    if(mode==='point') verdict();
  }
  function poseRequest(endpoint,payload){
    poseQueue=poseQueue.catch(()=>{}).then(()=>request(endpoint,payload));
    return poseQueue;
  }
  function failed(err,token=generation){
    if(!active(token))return;
    stop();
    el('buffer').hidden=true;
    note(err.message);
  }
  async function seekTo(i,token=generation){
    pos=i;
    renderPosition();
    try {
      if(source==='camera') await drawCamera(point().frame,token);
      else await poseRequest('control',{frame:i,playing:false});
    }catch(err){failed(err,token);}
  }
  function playButton(){
    el('play').innerHTML=icon(playing?'pause':'play');
    el('play').setAttribute('aria-label',playing?'일시 정지':'재생');
  }
  function stop(){
    playing=false;
    cancelAnimationFrame(raf);
    playButton();
  }
  async function play(){
    const token=generation, [lo,hi]=bounds();
    if(pos>=hi) await seekTo(lo);
    if(!active(token))return;
    playing=true;playButton();
    const start=performance.now(), first=point().frame;
    const tick=async now=>{
      if(!playing||!active(token))return;
      const f=first+(now-start)*clip.fps*Number(el('speed').value)/1000;
      let next=pos;
      while(next<hi && clip.points[next+1].frame<=f)next++;
      if(next!==pos) await seekTo(next,token);
      if(!playing||!active(token))return;
      if(pos>=hi) stop();
      else raf=requestAnimationFrame(tick);
    };
    raf=requestAnimationFrame(tick);
  }
  async function setSource(next){
    stop();
    const token=++generation;
    source=next;
    const pose=source==='pose';
    el('image').hidden=pose;
    el('pose').hidden=!pose;
    el('reset').hidden=!pose;
    el('buffer').hidden=false;
    highlight('source','source',source);
    el('source').querySelector('[data-source=camera]').disabled=!clip.has_video;
    try {
      if(pose){
        poseUsed=true;
        $('pose').removeAttribute('src');
        if(!el('pose').hasAttribute('src'))el('pose').src=data.viewer;
        await poseRequest('test-pose',{path:clip.path,frame:pos});
      }else{
        el('pose').removeAttribute('src');
        await drawCamera(point().frame,token);
      }
    }catch(err){failed(err,token);}
    if(active(token))el('buffer').hidden=true;
  }
  function setMode(next,number=0){
    stop();
    mode=next;win=number;
    const [lo,hi]=bounds();
    el('seek').min=lo;el('seek').max=hi;
    if(mode==='window')pos=lo;
    options();verdict();renderPosition();
  }
  function select(v){
    clip=v;
    el('image').removeAttribute('src');
    pos=Math.floor((clip.points.length-1)/2);
    el('title').textContent=clip.name;
    summary();table();setMode(mode);
    return setSource(clip.has_video?source:'pose');
  }
  function loadingState(value){
    evaluating=value;
    $('reload').disabled=value;
    $('add-test').disabled=value;
    $('export').disabled=value||el('content').hidden;
  }
  async function load(prefer=null,warnings=[]){
    if(evaluating)return;
    stop();
    const token=++generation, previous=clip?.key;
    $('subtitle').textContent='실험 8  ·  직접 촬영한 영상';
    let selected;
    el('content').hidden=true;
    loadingState(true);
    status('테스트 영상을 분석하고 있어요. 새 영상은 관절을 먼저 추출합니다.');
    note('');
    try {
      const result=await request('tests',{experiment:8});
      if(!active(token))return;
      if(result.experiment!=='실험 8')
        throw Error('실험 8 모델의 결과를 확인할 수 없습니다. P5를 다시 실행해 주세요.');
      report=result;
      $('subtitle').textContent=report.experiment+'  ·  배치 '+report.settings.batch_size+
        '  ·  최적 에폭 '+report.best_epoch+'  ·  직접 촬영한 영상  ·  '+samplingLabel(report.settings);
      note([...warnings,...report.issues].join('\n'));
      if(!report.videos.length){
        status('평가할 수 있는 영상이 없어요. 테스트 영상을 추가해 주세요.');
        return;
      }
      selected=report.videos.find(v=>prefer && v.name===prefer.name && v.actual===prefer.actual)
              ||report.videos.find(v=>v.key===previous)
              ||report.videos.find(v=>v.predicted!==v.actual)||report.videos[0];
      status('');
      el('content').hidden=false;
    }catch(err){
      if(active(token)){
        note(err.message);
        status('테스트 평가를 불러오지 못했어요.');
      }
    }finally{
      if(active(token))loadingState(false);
    }
    if(selected)await select(selected);
  }
  function leave(){
    generation++;
    stop();
    evaluating=false;
    $('reload').disabled=false;
    const used=poseUsed;
    poseUsed=false;
    el('pose').removeAttribute('src');
    return used;
  }
  async function submit(e){
    e.preventDefault();
    const form=el('form'), label=el('label').value, files=[...el('files').files];
    const dialog=el('dialog'), message=$('upload-msg'), issues=[];
    let prefer;
    for(const field of form.elements)field.disabled=true;
    dialog.oncancel=e=>e.preventDefault();
    try {
      for(const [i,file] of files.entries()){
        message.classList.remove('bad');
        message.textContent='영상 저장 중 · '+(i+1)+' / '+files.length;
        try{
          if(file.size>256*1024*1024)throw Error('256 MB 이하의 MP4 파일을 선택하세요.');
          const res=await fetch('/api/test-upload',{method:'POST',body:file,headers:{
            'Content-Type':'application/octet-stream','X-Label':label,'X-Filename':encodeURIComponent(file.name)
          }});
          const result=await res.json();
          if(!res.ok)throw Error(result.error||'영상을 저장하지 못했습니다.');
          prefer??={actual:label,name:result.name};
        }catch(err){issues.push(file.name+' · '+err.message);}
      }
    }finally{
      for(const field of form.elements)field.disabled=false;
      dialog.oncancel=null;
    }
    if(!prefer){
      message.classList.add('bad');
      message.textContent=issues.join('\n');
      return;
    }
    dialog.close();
    mode='video';source='camera';
    await load(prefer,issues);
  }
  function init(){
    $('add-test').onclick=()=>{
      stop();
      el('form').reset();
      $('upload-msg').textContent='';
      el('dialog').showModal();
    };
    $('cancel-add').onclick=()=>el('dialog').close();
    el('form').onsubmit=submit;
    el('play').onclick=()=>playing?stop():play();
    el('speed').onchange=()=>{if(playing){stop();play();}};
    el('reset').onclick=()=>poseRequest('control',{reset:true}).catch(err=>failed(err));
    el('seek').oninput=e=>{
      stop();
      const i=Number(e.target.value);
      if(source==='camera')seekTo(i);
      else{pos=i;renderPosition();}
    };
    el('seek').onchange=e=>{if(source==='pose')seekTo(Number(e.target.value));};
    el('clips').onclick=e=>{
      const b=e.target.closest('[data-index]');
      if(!b)return;
      select(report.videos[Number(b.dataset.index)]);
      if(el('stage').getBoundingClientRect().top<0)
        el('stage').scrollIntoView({block:'center',behavior:'smooth'});
    };
    el('source').onclick=e=>{
      const b=e.target.closest('[data-source]');
      if(b)setSource(b.dataset.source);
    };
    el('mode').onclick=e=>{
      const b=e.target.closest('[data-mode]');
      if(!b)return;
      setMode(b.dataset.mode);
      if(mode==='window')seekTo(pos);
    };
    el('options').onclick=el('table').onclick=e=>{
      if(e.target.closest('[data-point]')){
        mean=false;
        setMode('point');
        const first=clip.points.findIndex(p=>p.raw&&currentLabel(p)!==clip.actual);
        if(first>=0)seekTo(first);
        return;
      }
      const b=e.target.closest('[data-w],[data-smooth],[data-jump]');
      if(!b)return;
      stop();
      if(b.hasAttribute('data-w')){
        setMode('window',Number(b.dataset.w));
        seekTo(pos);
        if(el('table').contains(b))el('stage').scrollIntoView({block:'center',behavior:'smooth'});
      }else if(b.hasAttribute('data-smooth')){
        mean=b.dataset.smooth==='mean';options();verdict();
      }else seekTo(Number(b.dataset.jump));
    };
  }
  async function pause(){
    stop();
    if(source==='pose'){await poseQueue;await wait(120);}
    else {await drawCamera(point().frame,generation);await el('image').decode();}
  }
  async function capture(copy){
    copy.querySelector('#subtitle').textContent+='  ·  '+el('time').textContent;
    if(source==='pose'){
      const png=await request('render',{width:1440,height:800});
      const img=new Image();
      img.src=await dataUrl(png);
      copy.querySelector('#test-pose').replaceWith(img);
    }
  }
  function fileName(){
    return 'VolleyLab_'+report.experiment.replaceAll(' ','')+'_'+clip.name+'_'+mode+'_'+point().frame+'.png';
  }
  return {init,load,leave,pause,capture,fileName};
})();
