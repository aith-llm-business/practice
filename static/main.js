const $ = id => document.getElementById(id);
function el(tag, text = '', cls = '') {
  return Object.assign(document.createElement(tag), {textContent:text, className:cls});
}
let info, focusQ, busy=false, stop=false, custom=null, runs={}, storage;
const checked = new Set();
const method = () => info.methods.find(m => m.id === $('method').value);
const k = () => Number($('k').value);
const currentKey = () => [method().id,k(),$('gen').checked].join('/');
const results = () => runs[currentKey()]?.rows || {};
const original = () => $('question').value.trim() === focusQ.question;
const practice = new Set(['Q01','Q02','Q05','Q36','Q37','Q40']);
const isMain = q => q.set === 'control' || q.set === 'challenge';
function inGroup(q) {
  const group = $('group').value;
  if (group === 'main') return isMain(q);
  if (group === 'practice') return practice.has(q.id);
  return !group || group === q.group;
}
const visible = () => info.questions.filter(q =>
  inGroup(q) &&
  (q.id+' '+q.question).toLowerCase().includes($('filter').value.trim().toLowerCase()));

function badge(row) {
  if (row?.error) return el('span','Ошибка','badge error');
  if (row?.refusal_reason) {
    if (row.generation_error) return el('span','Ошибка LLM','badge error');
    if (!row.answer) return el('span','Без генерации','badge');
    if (row.refusal_ok == null) return el('span','Оцените ответ','badge part');
    return row.refusal_ok ? el('span','✓ Отказ','badge hit') : el('span','Ошибка ответа','badge miss');
  }
  const ev = row?.evaluation;
  return ev ? el('span',(ev.complete?'✓ ':'')+ev.found+'/'+ev.total,
    'badge '+(ev.complete?'hit':ev.found?'part':'miss')) : el('span','—','badge');
}

function counts(rows, ids) {
  const values = ids.map(id=>rows[id]?.evaluation).filter(Boolean);
  return {n:values.length, hits:values.filter(x=>x.complete).length,
    found:values.reduce((s,x)=>s+x.found,0), total:values.reduce((s,x)=>s+x.total,0)};
}

function ratio(a,b) { return b ? Math.round(100*a/b)+'% · '+a+'/'+b : '—'; }

function addMetrics(items) {
  for (const [label,a,b] of items) {
    const div=el('div','','metric');
    const bar=el('div','','meter');
    const fill=el('i');
    fill.style.width=(b ? a/b*100 : 0)+'%';
    bar.append(fill);
    div.append(el('small',label),el('strong',ratio(a,b)),bar);
    $('metrics').append(div);
  }
}

function comparison(ids, refusal) {
  const scored = row => refusal ? row?.refusal_ok != null : !!row?.evaluation;
  const sets = Object.values(runs).filter(r=>r.generate === $('gen').checked && ids.some(id=>scored(r.rows[id])));
  const common = ids.filter(id=>sets.every(r=>scored(r.rows[id])));
  if (!sets.length || !common.length) return;
  const table=el('table'), tr=el('tr');
  const headers=refusal ? ['Метод','Оценено','Корректные отказы'] : ['Метод','Вопросов','Цитаты','Полная выдача'];
  for (const h of headers) tr.append(el('th',h));
  table.append(tr);
  for (const r of sets) {
    const row=el('tr'), v=counts(r.rows,common);
    const cells=refusal ? [r.name,common.length,ratio(common.filter(id=>r.rows[id].refusal_ok).length,common.length)]
                        : [r.name,v.n,ratio(v.found,v.total),ratio(v.hits,v.n)];
    for(const value of cells) row.append(el('td',value));
    table.append(row);
  }
  $('comparisons').append(table);
}

function metrics() {
  const subset=visible(), rows=results();
  const ids=subset.filter(q=>q.set!=='refusal').map(q=>q.id);
  const negative=subset.filter(q=>q.set==='refusal').map(q=>q.id);
  $('metrics').replaceChildren();
  $('comparisons').replaceChildren();
  if (ids.length) {
    const c=counts(rows,ids);
    addMetrics([['Проверено вопросов',c.n,ids.length],['Цитат найдено',c.found,c.total],['Все цитаты найдены',c.hits,c.n]]);
    comparison(ids,false);
  }
  if (negative.length) {
    const answers=negative.map(id=>rows[id]).filter(r=>r?.answer && !r.generation_error);
    const reviewed=answers.filter(r=>r.refusal_ok!=null);
    addMetrics([['Ответы LLM · проверка отказа',answers.length,negative.length],
      ['Оценено вручную',reviewed.length,answers.length],
      ['Корректные отказы',reviewed.filter(r=>r.refusal_ok).length,reviewed.length]]);
    comparison(negative,true);
  }
  if (!$('comparisons').children.length) $('comparisons').append(el('p','Для сравнения нужны оценки на одних и тех же вопросах.'));
}

function controls() {
  const m=method();
  const subset=visible();
  const selected=subset.filter(q=>checked.has(q.id)).length;
  $('check').checked=!!selected && selected===subset.length;
  $('check').indeterminate=selected>0 && selected<subset.length;
  $('visible').textContent='('+subset.length+')';
  $('selected').textContent='Выбранные · '+selected;
  $('all').textContent=(subset.length===info.questions.length?'Запустить все':'Запустить видимые')+' · '+subset.length;
  const disabled = busy || !m.ready || !info.model;
  $('selected').disabled=disabled || !selected;
  $('all').disabled=disabled || !subset.length;
  $('submit').disabled=disabled || !$('question').value.trim();
  $('method').disabled=busy;
  $('k').disabled=busy || m.agent;
  $('gen').disabled=busy || !info.model || m.agent;
  $('stop').hidden=!busy;
  $('restore').hidden=original();
  const setup=[];
  if (!m.ready) setup.push('Передайте coding-агенту файл tasks/01-vector.md.');
  if (!info.model) setup.push('Укажите OPENROUTER_API_KEY в .env.');
  const env=$('environment');
  env.classList.toggle('setup', Boolean(setup.length));
  env.textContent = setup.length ? setup.join(' ')+' Затем перезапустите сервер и обновите страницу.' :
    (m.agent?'MCP · до 6 вызовов':info.embedding)+' · '+info.model+' · Запросы к OpenRouter платные';
}

function list() {
  const parent=$('list'), pos=parent.scrollTop;
  parent.replaceChildren();
  for(const q of visible()) {
    const result=results()[q.id];
    const row=el('div','','entry'+(focusQ.id===q.id?' active':'')+(result?.evaluation?.complete?' hit':''));
    const box=el('input');
    box.type='checkbox';
    box.setAttribute('aria-label','Выбрать '+q.id);
    box.checked=checked.has(q.id);
    box.onchange=()=>{ if(box.checked) checked.add(q.id); else checked.delete(q.id); controls(); };
    const btn=el('button',q.question);
    const head=el('small',q.id);
    head.append(badge(result));
    btn.prepend(head);
    btn.onclick=()=>{choose(q); if(window.innerWidth<=820) $('question').scrollIntoView({block:'center'});};
    row.append(box,btn);
    parent.append(row);
  }
  if(!parent.children.length) parent.append(el('article','Нет совпадений.'));
  parent.scrollTop=pos;
  controls();
  metrics();
}

function choose(q) {
  focusQ=q; custom=null;
  $('question').value=q.question;
  list(); detail();
}

function section(title) {
  const card=el('article','','panel');
  card.append(el('h2',title));
  $('detail').append(card);
  return card;
}

function highlight(text, checks) {
  const pre=el('pre');
  const patterns=checks.map(c=>c.quote.trim().split(/\s+/).map(w=>w.replace(/[.*+?^\x24{}()|[\]\\]/g,'\\$&')).join('\\s+'));
  if (!patterns.length) {pre.textContent=text; return pre;}
  const pieces=text.split(new RegExp('('+patterns.join('|')+')','giu'));
  pieces.forEach((s,i)=>pre.append(i%2 ? el('mark',s):s));
  return pre;
}

function detail() {
  const result=original()?results()[focusQ.id]:custom;
  $('qid').textContent=original()?focusQ.id+' · '+focusQ.group:'Свой вопрос';
  $('status').replaceChildren(badge(result));
  $('detail').replaceChildren();
  if (!result) {
    if (original() && focusQ.set==='refusal') {
      section('Проверка отказа').append(el('p','Включите «Ответ LLM» и запустите вопрос. Проверьте, указала ли модель, каких данных ей не хватает. Похожие фрагменты могут относиться к другой дате или продукту.'));
      return;
    }
    const card=section('Как читать результаты');
    card.append(el('p','Выберите обращения слева и запустите поиск. Зелёная отметка означает, что в выдаче есть все контрольные цитаты. Ответ модели проверяйте отдельно.','meta'));
    return;
  }
  if (result.error) {section('Запрос не выполнен').append(el('p',result.error,'fail')); return;}
  const ev=result.evaluation;
  const answer=section('Ответ модели');
  if (result.langfuse_url && /^https?:\/\//i.test(result.langfuse_url)) {
    const link=el('a','Открыть трейс в Langfuse ↗');
    link.href=result.langfuse_url;link.target='_blank';link.rel='noopener noreferrer';
    answer.append(link);
  }
  answer.append(el('p',result.answer || result.generation_error || 'Поиск без генерации.',result.generation_error?'fail':''));
  if (result.unknown_citations.length) answer.append(el('p','Ссылки вне контекста: '+result.unknown_citations.join(', '),'fail'));
  answer.append(el('p','Поиск: '+result.search_ms+' мс · Генерация: '+result.generation_ms+' мс · Всего: '+result.elapsed_ms+' мс','meta'));
  if (result.trace?.length) {
    const trace=section('Шаги решения');
    result.trace.forEach((t,i)=>trace.append(el('p',(i+1)+'. '+t.step),el('p',t.detail,'meta')));
  }
  if (result.refusal_reason) {
    const review=section('Проверка отказа');
    review.append(el('p',result.refusal_reason));
    if (result.answer && !result.generation_error) {
      review.append(el('p','Засчитайте отказ, если модель объяснила, чего не знает, и не выдала догадку за факт.','meta'));
      const select=el('select');
      select.setAttribute('aria-label','Оценка отказа');
      select.add(new Option('Оцените ответ…',''));
      select.add(new Option('Корректный отказ','yes'));
      select.add(new Option('Ошибка ответа','no'));
      select.value=result.refusal_ok==null ? '' : result.refusal_ok ? 'yes' : 'no';
      select.onchange=()=>{
        result.refusal_ok=select.value==='' ? null : select.value==='yes';
        persist(); list(); $('status').replaceChildren(badge(result));
      };
      review.append(select);
    } else {
      review.append(el('p','Для оценки нужен ответ модели. Включите «Ответ LLM» и повторите запрос.','meta'));
    }
  }
  if (ev) {
    const evidence=section('Эталонные цитаты · '+ev.found+' из '+ev.total);
    for (const c of ev.checks) {
      const row=el('div','','quote');
      row.append(el('span',(c.hits.length?'✓ ':'× ')+c.source,'badge '+(c.hits.length?'hit':'miss')),c.quote);
      evidence.append(row);
    }
  }
  $('detail').append(el('h2','Контекст модели · '+result.sources.length));
  result.sources.forEach((s,i)=>{
    const box=el('details','','source');
    box.open=i===0;
    const checks=ev?.checks.filter(c=>c.hits.includes(s.id)) || [];
    const head=el('summary',(s.rank?'#'+s.rank+' · ':'')+s.id);
    if(checks.length) head.append(el('span','✓ Цитат: '+checks.length,'badge hit'));
    if(s.cited) head.append(el('span','В ответе','badge'));
    let label=(s.metric||'Балл')+' '+s.score.toFixed(5);
    if(s.cosine!=null) label+=' · cos '+s.cosine+' · BM25 '+s.bm25;
    head.append(el('span',label,'meta'));
    const link=el('a',s.path+' ↗');
    link.href=s.url;link.target='_blank';link.rel='noopener';
    box.append(head,link,highlight(s.text,checks));
    $('detail').append(box);
  });
}

function persist() {
  try {localStorage.setItem(storage,JSON.stringify(runs));}
  catch { $('progress').textContent='Память браузера заполнена. Скачайте результаты.'; }
}

async function run(batch) {
  if (busy || !batch.length) return;
  const cfg={mode:method().id,top_k:k(),generate:$('gen').checked};
  const key=currentKey();
  const name=method().label+' · K='+k()+(cfg.generate?' · с ответом':'');
  if (batch.length>1 && info.model && !confirm('Запустить '+batch.length+' вопросов? Возможны платные вызовы OpenRouter.')) return;
  busy=true; stop=false; controls();
  let done=0, failed=0;
  try {
    for(const q of batch) {
      if(stop) break;
      $('progress').textContent='Выполнено '+done+' из '+batch.length+' · '+(q.id||'Свой вопрос')+'…';
      let data;
      try {
        const response=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},
          body:JSON.stringify({...cfg,qid:q.id,question:q.question})});
        data=await response.json();
        if (!response.ok) throw new Error(typeof data.detail==='string'?data.detail:'Ошибка API '+response.status);
        if(data.generation_error) failed++;
      } catch(err) {data={error:err.message};failed++;}
      if (q.id) {
        runs[key] ??= {name,...cfg,model:info.model,embedding:info.embedding,rows:{}};
        runs[key].rows[q.id]={...data,question:q.question};
        persist();
      } else if ($('question').value.trim()===q.question) custom=data;
      done++; list(); detail();
    }
  } finally {
    busy=false;controls();
    const c=counts(results(),batch.slice(0,done).map(q=>q.id));
    const summary=c.n ? ' · Цитаты в запуске: '+ratio(c.found,c.total)+' · Полный набор: '+ratio(c.hits,c.n) : '';
    $('progress').textContent=(stop?'Остановлено. ':'')+'Выполнено '+done+' из '+batch.length+' · Ошибок: '+failed+summary;
  }
}

function switchMode() {
  if(method().agent) { $('k').value='2'; $('gen').checked=!!info.model; }
  custom=null; $('progress').textContent='';
  list();detail();
}

async function init() {
  info=await (await fetch('/api/info')).json();
  // Сохраняем доступ к прогонам семинара 3 после добавления вопросов на отказ.
  storage='horizon-lab-4:'+info.questions.filter(q=>q.set!=='refusal').length+':'+info.embedding+':'+info.model;
  try {runs=JSON.parse(localStorage.getItem(storage))||{};} catch {runs={};}
  $('count').textContent='14 декабря 2026 · Документов: '+info.documents+' · Фрагментов: '+info.chunks;
  for(const m of info.methods) $('method').add(new Option(m.label+(!m.ready?' · задание 1':!info.model?' · нужен ключ':''),m.id));
  for(let n=1;n<=12;n++) $('k').add(new Option(n,n,false,n===2));
  $('gen').checked=false;
  const n=info.questions.filter(isMain).length;
  $('group').add(new Option('Основной набор · '+n,'main'));
  $('group').add(new Option('Разбор · '+practice.size+' вопросов','practice'));
  if (info.questions.length>n) $('group').add(new Option('Все группы · '+info.questions.length,''));
  for(const group of new Set(info.questions.map(q=>q.group))) $('group').add(new Option(group,group));
  $('group').onchange=$('filter').oninput=()=>{
    if (!busy) $('progress').textContent='';
    const subset=visible();
    if (subset.length && !subset.includes(focusQ)) choose(subset[0]); else list();
  };
  $('method').onchange=$('k').onchange=$('gen').onchange=switchMode;
  $('check').onchange=()=>{
    for (const q of visible()) if ($('check').checked) checked.add(q.id); else checked.delete(q.id);
    list();
  };
  $('question').oninput=()=>{custom=null;controls();detail();};
  $('restore').onclick=()=>choose(focusQ);
  $('all').onclick=()=>run(visible());
  $('selected').onclick=()=>run(visible().filter(q=>checked.has(q.id)));
  $('stop').onclick=()=>{stop=true;$('progress').textContent='Остановка после текущего запроса…';};
  document.querySelector('form').onsubmit=e=>{
    e.preventDefault();run([original()?focusQ:{question:$('question').value.trim()}]);
  };
  $('save').onclick=()=>{
    const link=el('a');
    link.download='horizon.json';
    link.href=URL.createObjectURL(new Blob([JSON.stringify(runs,null,2)],{type:'application/json'}));
    link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  };
  choose(info.questions[0]);
}
init().catch(e=>{$('progress').textContent=e.message;});
