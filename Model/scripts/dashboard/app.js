"use strict";
const $ = id => document.getElementById(id);
const icons = {
  test:'<rect x="3" y="4" width="18" height="16" rx="3"/><path d="m9 9 6 3-6 3z"/>',
  plus:'<path d="M4 12h16M12 4v16"/>',
  box:'<path d="m12 2 9 5v10l-9 5-9-5V7zM3 7l9 5 9-5m-9 5v10M7 5l9 5"/>',
  chart:'<path d="M3 3v18h18M6 15l5-6 4 3 6-8"/>',
  compare:'<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 10h18m-12 0v10m6-10v10"/>',
  camera:'<path d="M4 7h3l2-3h6l2 3h3a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2Z"/><circle cx="12" cy="13" r="4"/>',
  refresh:'<path d="M20 4v6h-6M4 20v-6h6M4 9a8.5 8.5 0 0 1 16 0M20 15a8.5 8.5 0 0 1-16 0"/>',
  focus:'<path d="M4 8V4h4m8 0h4v4m0 8v4h-4M8 20H4v-4"/><circle cx="12" cy="12" r="4"/>',
  pause:'<path d="M8 5v14m8-14v14" stroke-width="4"/>',
  play:'<path d="M6 4v16l14-8Z" fill="currentColor"/>',
  arrow:'<path d="M3 12h17m-6-6 6 6-6 6"/>',
  yes:'<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
  no:'<circle cx="12" cy="12" r="9"/><path d="m9 9 6 6m-6 0 6-6"/>'
};
const icon = key => `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" class="ico" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[key]}</svg>`;
document.querySelectorAll('[data-icon]').forEach(el => el.outerHTML = icon(el.dataset.icon));
const safe = value => String(value).replace(/[&<>"']/g, ch => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[ch]);
const pct = p => Number.isFinite(p) ? (p*100).toFixed(1)+'%' : '—';
const loss = l => l.toFixed(4);
const change = d => Number.isFinite(d) ? `<span class="${d>0?'positive':d<0?'negative':''}">${d>0?'+':''}${(d*100).toFixed(1)}%p</span>` : '—';
const sum = values => values.reduce((a,b)=>a+b,0);
const classOrder = ['Spike','Toss','Receive'];
const names = {Spike:'스파이크',Toss:'토스',Receive:'리시브'};
const className = k => names[k] || k;
const seqName = v => v.path.split('/').pop().replace(/\.[^.]+$/,'');
function samplingLabel(s) {
  if (s.sampling_method==='uniform_time_nearest' && s.sampling_seconds>0) {
    return `최대 ${s.sampling_seconds}초에서 ${s.sequence_length}장 균등 추출`;
  }
  return s.sampling_span > s.sequence_length
    ? `최대 ${s.sampling_span}프레임 중 ${s.sequence_length}장`
    : `연속 ${s.sequence_length}프레임`;
}
// 관찰 범위가 달라도 같은 영상의 같은 시작점들을 평가하면 정확도를 비교할 수 있다.
const comparable = (a,b) => b && a.split_id && a.split_id===b.split_id &&
  a.settings.sequence_length===b.settings.sequence_length && a.settings.stride===b.settings.stride &&
  a.videos.length===b.videos.length && a.videos.every((v,i)=>{
    const other=b.videos[i];
    return v.path===other.path && v.label===other.label && v.start===other.start && v.end===other.end;
  });
const titles = {motion:'배구 동작 분석', learning:'학습 결과', compare:'실험 비교', test:'테스트 평가'};
const wait = ms => new Promise(resolve => setTimeout(resolve,ms));
function pageFromHash() {
  const key=location.hash.slice(1);
  if (key==='test7' || key==='test8') {
    history.replaceState(null,'','#test');
    return 'test';
  }
  return Object.keys(titles).includes(key)?key:'motion';
}
let data, run, videos = [], index = 0, page = pageFromHash(), player, seeking = false;
let busy = false, timer, loading = 0;

function toast(text) {
  $('toast').textContent = text;
  $('toast').hidden = false;
  clearTimeout(timer);
  timer = setTimeout(()=> $('toast').hidden = true, 3800);
}
async function request(path, payload) {
  const res = await fetch('/api/'+path, payload == null ? {} : {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)
  });
  if (!res.ok) throw Error((await res.json().catch(()=>({}))).error || '서버 응답을 확인해 주세요.');
  return path==='render' ? res.blob() : res.json();
}

function prediction(v, model=run) {
  if (!v.probabilities) return {};
  const probs = v.probabilities;
  const confidence = Math.max(...probs);
  const predicted = Object.keys(model.labels).find(k=>model.labels[k]===probs.indexOf(confidence));
  return {predicted, confidence, ok:v.label===predicted};
}
function renderVideoInfo() {
  const v = videos[index];
  if (!v) return;
  const {predicted, confidence, ok} = prediction(v);
  const badge = predicted ? (ok?'정답':'오답') : '학습 전';
  const state = predicted ? (ok?'good':'bad') : '';
  const bars = classOrder.map(label=>{
    const prob = v.probabilities?.[run?.labels[label]];
    return `<div class="prob ${label===predicted?'winner':''}"><span>${label}</span>
      <div class="track"><span style="width:${(prob??0)*100}%"></span></div>
      <span>${pct(prob)}</span></div>`;
  }).join('');
  const length = run?.settings.sequence_length ?? data.length;
  const stride = run?.settings.stride ?? data.stride;
  const windows = v.windows ?? Math.max(0, 1+Math.floor((player.frames-length)/stride));
  const prior = data.runs[data.runs.indexOf(run)-1];
  const previous = comparable(run,prior) && prior.videos.find(clip=>clip.path===v.path);
  const last = previous && prediction(previous,prior);
  const detail = last ? `직전 실험 · ${safe(prior.name)} · ${safe(className(last.predicted))} ${pct(last.confidence)}` :
    predicted ? `${samplingLabel(run.settings)} · ${windows}개 구간의 예측 확률 평균` :
      '학습을 마치면 이 영상의 예측 확률이 표시됩니다.';
  $('prediction').innerHTML = `
    <div class="row"><h2>영상별 분류 결과</h2><span class="tag ${state}">${badge}</span></div>
    <div class="pair">
      <div><small>실제 동작</small><strong>${safe(className(v.label))}</strong></div>
      ${icon('arrow')}
      <div><small>예측 동작</small><strong class="${state || 'muted'}">${safe(className(predicted) || '—')}</strong></div>
    </div>
    <div class="row"><h3>예측 신뢰도</h3><span class="confidence">${pct(confidence)}</span></div>
    <div class="probs">${bars}</div>
    <div class="foot"><strong>${safe(seqName(v))}</strong> · ${player.frames}프레임 · ${Number(player.fps.toFixed(2))} fps<br>
      ${detail}</div>`;
  $('count').textContent = videos.length;
  $('video-score').textContent = predicted ?
    `영상별 정답 ${videos.filter(x=>prediction(x).ok).length} / ${videos.length}개` : '키포인트 미리보기';
  $('clips').innerHTML = videos.map((clip,i)=>{
    const verdict = prediction(clip);
    const status = verdict.predicted ? `<span class="${verdict.ok?'good':'bad'}" title="${verdict.ok?'정답':'오답'}">${icon(verdict.ok?'yes':'no')}</span>` :
      i===index ? `<span class="playmark">${icon('box')}</span>` : '';
    const bottom = verdict.predicted ? `예측 ${safe(className(verdict.predicted))} · ${pct(verdict.confidence)}` : safe(seqName(clip));
    const number=seqName(clip).match(/\d+$/)?.[0] ?? String(i+1).padStart(2,'0');
    return `<button class="clip" data-i="${i}" aria-pressed="${i===index}" title="${safe(seqName(clip))}">
      <div class="row"><span>${safe(className(clip.label))} ${number}</span>${status}</div>
      <small>${bottom}</small></button>`;
  }).join('');
}

function showState(value) {
  if (seeking) return;
  if (player?.playing!==value.playing) {
    $('toggle').innerHTML=icon(value.playing?'pause':'play');
    $('toggle').title=value.playing?'일시 정지':'재생';
    $('toggle').setAttribute('aria-label',$('toggle').title);
  }
  player=value;
  $('speed').value=value.speed;
  $('seek').max=value.frames-1;
  $('seek').value=value.frame;
  updateSeek();
}
function updateSeek() {
  const range=$('seek');
  range.style.setProperty('--pos', (100*range.value/Math.max(1,range.max))+'%');
  $('counter').textContent=`${Number(range.value)+1} / ${Number(range.max)+1}`;
}
let command = Promise.resolve();
function control(body) {
  command=command.then(async()=>showState(await request('control',body))).catch(e=>toast(e.message));
  return command;
}
async function choose(i) {
  const video=videos[i];
  if (!video) return;
  if (!$('pose').getAttribute('src')) $('pose').src=data.viewer;
  const current=++loading;
  try {
    const result=await request('load',{path:video.path});
    if (loading!==current) return;
    index=i;
    showState(result);
    renderVideoInfo();
    if (page!=='motion') await control({playing:false});
  } catch (err) {
    $('warning').textContent=err.message;
    $('warning').hidden=false;
  }
}
$('toggle').onclick=()=>control({playing:!player.playing});
$('home').onclick=()=>control({reset:true});
$('speed').onchange=e=>control({speed:Number(e.target.value)});
$('clips').onclick=e=>{
  const clip=e.target.closest('[data-i]');
  if (clip) choose(Number(clip.dataset.i));
};
$('seek').oninput=()=>{
  seeking=true;
  updateSeek();
};
$('seek').onchange=async e=>{
  const frame=Number(e.target.value);
  seeking=false;
  await control({frame,playing:false});
};
async function syncPlayer() {
  if (!document.hidden && !busy && !seeking && player && page==='motion' && player.playing) {
    const before=player;
    try {
      const state=await request('state');
      if (before===player) showState(state);
    } catch { toast('연결이 끊겼어요. 대시보드 서버를 확인해 주세요.'); }
  }
  setTimeout(syncPlayer,110);
}

function empty(iconName,title,text) {
  return `<div class="empty panel">${icon(iconName)}<h2>${title}</h2><p>${text}</p></div>`;
}
function metric(label,value,style='') {
  return `<div class="panel metric ${style}"><small>${label}</small><strong>${value}</strong></div>`;
}

// 학습과 검증은 같은 눈금에서 비교하고 최적 에폭은 점선과 점으로 표시한다.
function plot(metricKey,title) {
  const history=run.history, accuracy=metricKey==='acc';
  const maxY=accuracy ? 1 : Math.max(.1,Math.ceil(Math.max(...history.map(h=>Math.max(h.train_loss,h.val_loss)))*10)/10);
  const x=i=>history.length===1?280:46+460*i/(history.length-1);
  const y=n=>157-139*n/maxY;
  const best=history.findIndex(h=>h.epoch===run.best_epoch);
  let svg='';
  for (let i=0;i<=4;i++) {
    const val=maxY*i/4;
    svg+=`<path d="M46 ${y(val)}H506" stroke="#e7eaf2"/><text x="38" y="${y(val)+4}" text-anchor="end">${accuracy?(25*i)+'%':val.toFixed(2)}</text>`;
  }
  const labels=new Set(Array.from({length:6},(_,i)=>Math.round((history.length-1)*i/5)));
  for (const i of labels) svg+=`<text x="${x(i)}" y="176" text-anchor="middle">${history[i].epoch}</text>`;
  svg+=`<path d="M${x(best)} 12V157" stroke="#9b9fce" stroke-dasharray="4 4"/>`;
  for (const [kind,color] of [['train','#018d80'],['val','#5154d8']]) {
    const points=history.map((h,i)=>[x(i),y(h[kind+'_'+metricKey])]);
    svg+=`<polyline points="${points.join(' ')}" stroke="${color}" stroke-width="2.6" stroke-linejoin="round" fill="none"/>
      <circle cx="${x(best)}" cy="${points[best][1]}" r="4.5" stroke="white" stroke-width="1.5" fill="${color}"/>`;
  }
  return `<article class="panel graph"><div class="row"><h2>${title}</h2>
      <div class="legend"><b><span class="dot train"></span>학습</b><b><span class="dot"></span>검증</b></div></div>
      <svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="에폭별 ${title}" class="plot" viewBox="0 0 524 191" fill="#66748a">${svg}<text x="520" y="190" text-anchor="end">Epoch</text></svg></article>`;
}

function learning() {
  if (!run) return empty('chart','아직 학습 결과가 없어요','데이터셋 생성 후 학습을 완료하면 에폭별 정확도와 손실, 검증 혼동 행렬을 볼 수 있어요.');
  // Baseline의 클래스 번호가 달라도 실제 동작(행)과 예측 동작(열)을 같은 순서로 표시한다.
  const classes=Object.keys(run.labels).sort((a,b)=>classOrder.indexOf(a)-classOrder.indexOf(b));
  const ids=classes.map(name=>run.labels[name]);
  const mat=ids.map(i=>ids.map(j=>run.confusion_matrix[i][j]));
  const b=run.best, n=sum(mat.map(sum));
  const scores=mat.map((row,i)=>({label:className(classes[i]),correct:row[i],total:sum(row)}));
  const s=run.settings;
  const rates = scores.map(a=>a.total ? pct(a.correct/a.total) : '—');
  const cells=mat.map((row,i)=>{
    return `<small>${safe(className(classes[i]))}</small>`+row.map((v,j)=>{
      const rate=v/Math.max(1,sum(row));
      const bg=i===j?`rgba(81,84,216,${.07+.93*rate})`:v?`rgba(206,62,84,${.05+.8*rate})`:'#f1f4f8';
      return `<div style="background:${bg};color:${rate>.61?'white':'#253451'}">${v}</div>`;
    }).join('');
  }).join('');
  return `<div class="metrics">
    ${metric('최적 에폭',b.epoch+` <small>/ ${run.history.length}</small>`)}
    ${metric('학습 정확도',pct(b.train_acc))}
    ${metric('검증 정확도',pct(b.val_acc),'primary-metric')}
    ${metric('학습 손실',loss(b.train_loss))}
    ${metric('검증 손실',loss(b.val_loss))}
  </div>
  <div class="graphs">${plot('acc','정확도')+plot('loss','손실')}</div>
  <div class="matrix-section">
    <article class="panel summary">
      <div class="row"><h2>검증 혼동 행렬</h2><small>행은 실제 동작 · 열은 예측 동작</small></div>
      <div class="matrix"><small>구간 수</small>${classes.map(c=>`<small>${safe(className(c))}</small>`).join('')}${cells}</div>
    </article>
    <article class="panel summary">
      <div class="row"><h2>동작별 검증 결과</h2><small>${samplingLabel(s)} · ${n}개 구간</small></div>
      <table class="compact"><thead><tr><th>동작</th><th>구간 수</th><th>정답</th><th>재현율</th></tr></thead>
      <tbody>${scores.map((a,i)=>`<tr><td>${safe(a.label)}</td><td>${a.total}</td><td>${a.correct}</td><td>${rates[i]}</td></tr>`).join('')}</tbody></table>
      ${run.toss_08_windows ? `<small>Toss_08 앞 5개 구간 정답 ${run.toss_08_windows.first_five_correct} / 5</small>` : ''}
    </article>
  </div>`;
}

function compare() {
  const runs=data.runs;
  if (!run) return empty('compare','아직 비교할 실험이 없어요','첫 학습 결과부터 순서대로 기록해요. 같은 검증 영상으로 실험하면 이전 결과와의 차이도 표시됩니다.');
  const peers=runs.filter(r=>r===run || comparable(run,r));
  const top=peers.reduce((a,b)=>a.best.val_acc>=b.best.val_acc?a:b);
  const previous=runs[runs.indexOf(run)-1];
  const diff=comparable(run,previous)?run.best.val_acc-previous.best.val_acc:null;
  const referenceId=run.settings.reference_run_id;
  const reference=referenceId && peers.find(r=>r!==run && r.id===referenceId);
  const rangeChanged=diff!==null && samplingLabel(run.settings)!==samplingLabel(previous.settings);
  return `<div class="metrics">
    ${metric('선택 실험 · 검증 정확도',pct(run.best.val_acc),'primary-metric')}
    ${metric('직전 실험 대비',change(diff))}
    ${metric('같은 분할과 시작점에서 최고',`<span class="metric-title">${safe(top.name)} · ${pct(top.best.val_acc)}</span>`)}
    </div>
    <article class="panel comparison">
      <div class="row"><h2>실험별 성능</h2><small>실험마다 검증 정확도가 가장 높았던 에폭 기준</small></div>
      <div class="table-wrap"><table><thead><tr>
      <th>실험</th><th>모델</th><th>최적 에폭</th><th>학습 정확도</th><th>검증 정확도</th><th>학습 손실</th><th>검증 손실</th><th>직전 대비</th></tr></thead>
      <tbody>${runs.map((r,i)=>{
        const b=r.best, prior=runs[i-1];
        return `<tr class="${r===run?'chosen':''}"><td><button data-row="${i}">${safe(r.name)}</button>
          <small>${safe(r.created_at.slice(5,16).replace('T',' '))}</small></td>
          <td>${safe(r.model)}</td><td>${b.epoch} / ${r.history.length}</td>
          <td>${pct(b.train_acc)}</td><td class="accent"><b>${pct(b.val_acc)}</b></td><td>${loss(b.train_loss)}</td><td>${loss(b.val_loss)}</td>
          <td>${comparable(r,prior)?change(b.val_acc-prior.best.val_acc):'—'}</td></tr>`;
      }).join('')}</tbody></table></div>
      <p>영상 분할과 구간 시작점, 입력 장수가 같은 실험끼리 검증 정확도 차이(%p)를 표시합니다.
        ${reference ? `<b>${safe(run.name)}의 검증 정확도는 ${safe(reference.name)} 대비 ${change(run.best.val_acc-reference.best.val_acc)}입니다.</b>` : ''}
        ${rangeChanged ? `<br>관찰 범위 변경 · ${samplingLabel(previous.settings)} → ${samplingLabel(run.settings)}` : ''}</p>
    </article>`;
}

function displayPage() {
  for (const key of Object.keys(titles)) $(key).hidden = key!==page;
  for (const el of document.querySelectorAll('nav button')) {
    if (el.dataset.page===page) el.setAttribute('aria-current','page');
    else el.removeAttribute('aria-current');
  }
  $('title').textContent=titles[page];
  const desc=run ? `${run.name}  ·  ${run.model}  ·  최적 에폭 ${run.best_epoch}${page==='learning'?`  ·  배치 ${run.settings.batch_size}  ·  학습률 ${run.settings.learning_rate}`:''}` : '학습 전  ·  검증용 키포인트';
  $('subtitle').textContent=page==='test'?'직접 촬영한 영상':
    page==='compare'?`총 ${data.runs.length}개 실험  ·  검증 구간 기준`:desc;
  $('run').parentNode.hidden=page==='test'||!data.runs.length;
  $('test-tools').hidden=page!=='test';
  $('learning').innerHTML=learning();
  $('compare').innerHTML=compare();
  $('export').disabled=page==='test' ? true : page==='motion'?!videos.length:!run;
  runActions.render();
}
let wasPlaying=false;
async function openPage(next) {
  if (page===next || !data || busy) return;
  if (page==='motion' && player) {
    wasPlaying=player.playing;
    await control({playing:false});
  }
  if (page==='test' && testTab.leave()) player=null;
  page=next;
  history.replaceState(null,'',page==='motion'?location.pathname+location.search:'#'+page);
  displayPage();
  if (page==='test') await testTab.load();
  if (page==='motion' && videos.length && !player) await choose(index);
  else if (page==='motion' && wasPlaying) await control({playing:true});
}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>openPage(b.dataset.page));
window.addEventListener('hashchange',()=>{
  if (busy) return;
  const next=pageFromHash();
  if (!data) page=next;
  else openPage(next);
  window.scrollTo(0,0);
});
$('compare').onclick=e=>{
  const b=e.target.closest('[data-row]');
  if (b) { $('run').value=b.dataset.row; selectRun(); }
};
async function selectRun() {
  const last=videos[index]?.path;
  run=data.runs[Number($('run').value)];
  videos=[...(run?.videos ?? data.preview)].sort((a,b)=>
    classOrder.indexOf(a.label)-classOrder.indexOf(b.label) || a.path.localeCompare(b.path));
  $('motion-content').hidden=!videos.length;
  $('no-videos').hidden=!!videos.length;
  if (!videos.length) $('no-videos').innerHTML=empty('box','검증 영상이 없어요',run?'이 실험에는 영상별 예측이 없습니다. p2에서 검증 목록을 만든 후 기록한 실험을 선택하세요.':'data/raw_keypoints에 클래스별 키포인트가 있는지 확인하세요.');
  displayPage();
  if (page==='test') return testTab.load();
  if (videos.length) {
    const match=videos.findIndex(v=>v.path===last);
    if (match>=0 && player) { index=match; renderVideoInfo(); }
    else if (page==='motion') await choose(0);
    else { player=null; index=Math.max(0,match); }
  }
}
$('run').onchange=selectRun;
async function reload(preferredId) {
  if (data && page==='test') return testTab.load();
  $('reload').disabled=true;
  try {
    data=await request('report');
    if (page==='motion' && !$('pose').getAttribute('src')) $('pose').src=data.viewer;
    $('warning').hidden=!data.skipped.length;
    $('warning').textContent=`읽을 수 없는 기록  ${data.skipped.join(', ')}`;
    $('run').innerHTML=data.runs.map((r,i)=>`<option value="${i}">${safe(r.name)} · ${safe(r.model)} · ${safe(r.created_at.slice(5,19).replace('T',' '))}</option>`).join('');
    $('run').parentNode.hidden=!data.runs.length;
    const preferred=data.runs.findIndex(r=>r.id===preferredId);
    $('run').selectedIndex=preferred>=0 ? preferred : data.runs.length-1;
    await selectRun();
  } catch(err) {
    $('warning').textContent=err.message;
    $('warning').hidden=false;
    console.error(err);
  } finally { $('reload').disabled=false; }
}
$('reload').onclick=()=>reload();

// 같은 브라우저에서 그래프와 표를 그려 외부 서비스 없이 2배 해상도로 저장한다.
const dataUrl = blob => new Promise((resolve,reject)=>{
  const reader=new FileReader();
  reader.onload=()=>resolve(reader.result);
  reader.onerror=reject;
  reader.readAsDataURL(blob);
});
async function saveReport() {
  if (busy) return;
  busy=true;
  const resume=page==='motion' && player?.playing;
  $('export').disabled=true;
  try {
    if (page==='motion') {
      await control({playing:false});
      await wait(120);
    }
    if (page==='test') await testTab.pause();
    const root=$('report');
    const copy=root.cloneNode(true);
    copy.className='capture report-frame';
    copy.querySelectorAll('[hidden],.run-menu,#home,.player,#warning,#add-test,#test-reset,.no-export').forEach(e=>e.remove());
    if (page==='test') await testTab.capture(copy);
    if (page==='motion') {
      const {width,height}=$('pose').getBoundingClientRect();
      const png=await request('render',{width:Math.round(width*2),height:Math.round(height*2)});
      const img=new Image();
      img.src=await dataUrl(png);
      copy.querySelector('iframe').replaceWith(img);
      copy.querySelector('.stage').style.minHeight=height+'px';
      copy.querySelector('#subtitle').textContent+=`  ·  ${seqName(videos[index])}  ·  ${player.frame+1} / ${player.frames}프레임`;
    }
    // 좁은 브라우저에서도 보고서용 표가 잘리지 않게 전체 폭을 확보한다.
    const width=page==='compare' ? Math.max(1224,root.querySelector('table').scrollWidth+52) : 1224;
    copy.style.width=width+'px';
    const measure=document.createElement('div');
    measure.style.cssText='position:absolute;top:0;left:-100000px;';
    measure.append(copy);
    document.body.append(measure);
    const height=copy.offsetHeight;
    measure.remove();
    const style=document.createElement('style');
    style.textContent=Array.from(document.styleSheets).flatMap(sheet=>Array.from(sheet.cssRules))
      .filter(r=>r.type!==CSSRule.MEDIA_RULE).map(r=>r.cssText).join('\n');
    copy.prepend(style);
    const xml=new XMLSerializer().serializeToString(copy);
    const svg=`<svg xmlns="http://www.w3.org/2000/svg" width="${width*2}" height="${height*2}" viewBox="0 0 ${width} ${height}"><foreignObject width="${width}" height="${height}">${xml}</foreignObject></svg>`;
    const img=new Image();
    img.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(svg);
    await img.decode();
    const canvas=document.createElement('canvas');
    canvas.width=width*2;
    canvas.height=height*2;
    canvas.getContext('2d').drawImage(img,0,0);
    const link=document.createElement('a');
    const file=page==='motion'?'_'+seqName(videos[index]):'';
    link.download=page==='test' ? testTab.fileName() : `VolleyLab_${run?.id||'preview'}_${page}${file}.png`;
    link.href=canvas.toDataURL('image/png');
    link.click();
    toast('PNG를 저장했어요.');
  } catch(err) {
    toast('PNG 저장 실패 · '+err.message);
    console.error(err);
  } finally {
    if (resume) await control({playing:true});
    busy=false;
    $('export').disabled=false;
  }
}
$('export').onclick=saveReport;
testTab.init();
reload();
syncPlayer();
