"use strict";

// 화면에는 실행 시각을, 서버에는 중복되지 않는 실행 ID를 전달한다.
const runActions = (() => {
  const dialog = document.createElement('dialog');
  dialog.id = 'run-dialog';
  dialog.setAttribute('aria-labelledby', 'run-dialog-title');
  document.body.append(dialog);
  const when = r => r.created_at.slice(0,19).replace('T',' ');
  const trash = '<svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7M14 10v7"/></svg>';
  const info = r => `<div class="run-details"><strong>${safe(r.name)}</strong>
    <small>${safe(when(r))}</small><div>${safe(r.model)}</div></div>`;
  let pending = false;
  dialog.oncancel = e => { if (pending) e.preventDefault(); };

  function show(title, content) {
    dialog.innerHTML = `<h2 id="run-dialog-title">${title}</h2>${content}
      <p role="alert" class="bad" hidden></p>`;
    dialog.querySelector('[data-dismiss]').onclick = () => dialog.close();
    dialog.showModal();
  }
  async function update(record, remove) {
    if (pending) return;
    pending = true;
    const buttons = dialog.querySelectorAll('button');
    for (const b of buttons) b.disabled = true;
    try {
      await request(remove ? 'run-delete' : 'run-restore', {id:record.id});
      dialog.close();
      await reload(remove ? run?.id : record.id);
      toast(remove ? '목록에서 삭제했어요. 삭제한 기록에서 복구할 수 있어요.' : '기록을 복구했어요.');
    } catch (err) {
      const error = dialog.querySelector('[role=alert]');
      error.textContent = err.message;
      error.hidden = false;
    } finally {
      for (const b of buttons) b.disabled = false;
      pending = false;
    }
  }
  function confirmDelete(record) {
    show('이 실행 기록을 목록에서 삭제할까요?', `
      ${info(record)}
      <p>선택한 실행만 대시보드에서 사라집니다. 모델과 원본 파일은 유지되며 언제든 복구할 수 있습니다.</p>
      <div class="actions"><button type="button" data-dismiss autofocus>취소</button>
        <button type="button" class="primary remove-run">기록 삭제</button></div>`);
    dialog.querySelector('.remove-run').onclick = () => update(record, true);
  }
  function showDeleted() {
    const removed = [...data.deleted].reverse();
    show('삭제한 기록', `
      <div class="removed-runs">${removed.map((r,i)=>`<div class="row">${info(r)}
        <button type="button" data-restore="${i}" class="accent">복구</button></div>`).join('')}</div>
      <div class="actions"><button type="button" data-dismiss autofocus>닫기</button></div>`);
    for (const button of dialog.querySelectorAll('[data-restore]')) {
      button.onclick = () => update(removed[Number(button.dataset.restore)], false);
    }
  }
  function render() {
    const compare = $('compare');
    const header = compare.querySelector('.comparison > .row');
    if (data.deleted?.length) {
      const restore = document.createElement('button');
      restore.className = 'no-export show-deleted';
      restore.textContent = `삭제한 기록 (${data.deleted.length})`;
      restore.onclick = showDeleted;
      if (header) header.append(restore);
      else compare.prepend(restore);
    }
    if (!header) return;
    const table = compare.querySelector('table');
    table.tHead.rows[0].insertAdjacentHTML('beforeend', '<th scope="col" class="no-export run-manage">관리</th>');
    for (const [i,row] of Array.from(table.tBodies[0].rows).entries()) {
      const record = data.runs[i];
      const cell = row.insertCell(-1);
      cell.className = 'no-export run-manage';
      const button = document.createElement('button');
      button.className = 'delete-record';
      button.title = `${record.name} · ${when(record)} 기록 삭제`;
      button.setAttribute('aria-label',button.title);
      button.innerHTML = trash + '삭제';
      button.onclick = () => confirmDelete(record);
      cell.append(button);
    }
  }
  return {render};
})();
