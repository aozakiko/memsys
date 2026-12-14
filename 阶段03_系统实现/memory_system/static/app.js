"use strict";
const $ = id => document.getElementById(id);
const val = id => $(id).value.trim();
const escapeText = s => String(s ?? "").replace(/[&<>"']/g, ch => ({
  "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"
}[ch]));
const state = {active:"有效", superseded:"已被取代", archived:"已归档", pending:"待确认"};
const kind = {fact:"事实", episode:"情节", preference:"偏好", summary:"摘要"};
const eventNames = {inserted:"写入记忆", updated:"新版本生效", accessed:"访问记忆",
  superseded:"旧版本失效", archived:"转入归档", restored:"从归档恢复", deleted:"删除记忆",
  pending_conflict:"等待冲突确认", pending_extraction:"等待抽取确认", consolidated:"生成摘要",
  confirmed_duplicate:"确认重复"};
const reasons = {conflict_superseded:"新版本已生效", time_decay_idle:"超过闲置期限",
  capacity_lru_k:"达到容量上限", consolidated:"整合为摘要"};
const routes = {vector:"向量", lexical:"字面", structure:"结构"};
const local = stamp => new Date(Date.parse(stamp)+28800000).toISOString().slice(0,16).replace("T"," ");
const short = stamp => local(stamp).slice(5);
const date = iso => iso.slice(5).replace("-"," 月 ")+" 日";
const badge = v => `<span class="tag ${escapeText(v.status)}">${state[v.status] || "未知"}</span>`;
const small = s => `<p class="small">${escapeText(s)}</p>`;
function showError(e){
  $("error").textContent = e.message;
  $("error").hidden = false;
  $("error").scrollIntoView({block:"nearest"});
}
async function api(path, body){
  const r = await fetch("/api/"+path, body ? {method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify(body)} : {});
  const data = await r.json();
  if(!r.ok) throw new Error(data.error || "服务请求失败");
  return data;
}
function timeline(events, records, filter, demo=false){
  const byId = new Map(records.map(x=>[x.id,x]));
  const visible = events.filter(e=>!filter || e.memory_id===filter);
  return visible.reverse().map(e=>{
    const m = byId.get(e.memory_id), replacement = byId.get(e.replacement_id);
    const text = [m ? "V"+m.version : e.memory_id.slice(0,8)];
    if(!demo && m) text.push(m.predicate);
    if(replacement) text.push("由 V"+replacement.version+" 取代");
    if(e.reason) text.push(reasons[e.reason] || e.reason);
    if(e.read_snapshot!=null) text.push("读取快照 #"+e.read_snapshot);
    if(e.event_time && demo) text.push("截止 "+date(local(e.event_time).slice(0,10)));
    if(e.event==="updated" && m?.replaces.length)
      text.push("替代 "+m.replaces.map(k=>byId.has(k)?"V"+byId.get(k).version:k.slice(0,8)).join("、"));
    return `<div class="event"><div class="title"><strong>${escapeText(eventNames[e.event] || e.event)}</strong>
      <time>${demo?short(e.at):local(e.at)}</time></div><p>${escapeText(text.join(" · "))}</p></div>`;
  }).join("") || small("当前范围暂无事件。");
}

let replay, step=0, filter="";
function explain(f){
  const a=f.action, v=f.versions[0];
  return [
    `“${a.text || ""}”\n结合上一句选课记录，将日期写入数据库原理的实验安排。`,
    `学习助手从快照 #${a.snapshot} 读取实验通知。原版本累计访问 ${v.access_count} 次。`,
    `“${a.text || ""}”\n收到通知时，旧版本失效，新版本生效。`,
    "按 3 月 1 日的记录回看，助手读到当时有效的旧通知。两次提问使用不同的查询时点。",
    "旧通知已压缩归档。普通历史检索不再返回它，勾选“包含归档”可按需查询。",
    `旧通知恢复为历史版本，当前截止日期仍为 ${date(f.current.fact.object)}。重新打开存储后，事件和检索结果一致。`
  ][step];
}
function renderEvents(){
  const f = replay.frames[step];
  $("filters").innerHTML = [{id:"",version:0},...f.versions].map(m=>
    `<button data-version="${m.id}" aria-pressed="${filter===m.id}">${m.id?"版本 V"+m.version:"全部"}</button>`).join("");
  $("events").innerHTML=timeline(f.events,f.versions,filter,true);
  $("eventCount").textContent=$("events").childElementCount+" 条事件";
}
function evidence(probe, label){
  const m=probe.fact;
  const scale=`快照 #${probe.snapshot} · ${probe.candidates} 个候选 · 记忆包 ${probe.used} / ${probe.budget} 字节`;
  if(!m) return small(label+"：没有匹配的截止日期。");
  return `<blockquote><b>${label} · V${m.version}</b><br>${escapeText(m.content)}</blockquote>`+
    small(`来源：${m.sources.join("、")} · ${m.routes.map(r=>routes[r]).join(" / ")} · 排序分 ${m.score.toFixed(3)}`)+small(scale);
}
function renderStep(n){
  step=n;
  const f=replay.frames[n];
  if(!f.versions.some(m=>m.id===filter)) filter="";
  $("back").disabled = n===0;
  $("next").textContent = n===5?"从头回放 ↺":"下一步 →";
  $("steps").innerHTML = replay.frames.map((s,i)=>
    `<button data-step="${i}" class="${i<n?"past":""}" aria-current="${i===n?"step":"false"}"><b>${i<n?"✓":i+1}</b>${s.label}</button>`).join("");
  $("moment").textContent="步骤 0"+(n+1)+" / 06　·　"+local(f.at);
  $("stage").textContent=f.label;
  $("why").textContent=explain(f);
  $("seq").textContent="已提交快照 #"+f.current.snapshot;
  $("versions").innerHTML=f.versions.map(m=>`
    <div class="version"><span class="tag">V${m.version}</span>
    <div><strong>${m.object || "归档存储"}</strong>
    <div class="small interval"><span>生效 ${short(m.valid_from)} 至 ${m.valid_to?short(m.valid_to):"当前"}</span>
    <span>访问 ${m.access_count} 次</span></div></div>
    ${badge(m)}</div>`).join("");
  $("question").textContent=replay.question;
  const answer=(label,p)=>`<div class="answer">${label}<strong>${p.fact?date(p.fact.object):"未命中"}</strong></div>`;
  $("answers").innerHTML=answer("当前记录",f.current)+(f.history?answer("3 月 1 日记录",f.history):"");
  $("archiveOption").hidden=!f.expanded;
  $("archiveRead").checked=false;
  $("evidenceBody").innerHTML=evidence(f.current,"当前")+(f.history?evidence(f.history,"历史"):"");
  if(f.expanded) $("archiveRead").onchange=()=>{
    const p=$("archiveRead").checked?f.expanded:f.history;
    $("answers").innerHTML=answer("当前记录",f.current)+answer("3 月 1 日记录",p);
    $("evidenceBody").innerHTML=evidence(f.current,"当前")+evidence(p,"历史");
  };
  $("note").textContent="独立演示库 · 模拟时间（北京时间） · 离线哈希向量 · 日期取自命中的事实字段"+
    (n===5?" · 重启核验通过 #"+replay.verified_seq:"");
  renderEvents();
}
async function run(){
  $("error").hidden=true;
  $("waiting").hidden=false;
  for(const id of ["again","next","back"]) $(id).disabled=true;
  $("loaded").hidden=true;
  try{
    replay=await api("replay",{});
    filter="";
    renderStep(0);
    $("loaded").hidden=false;
    $("next").disabled=false;
  }catch(e){showError(e)}
  finally{$("again").disabled=false;$("waiting").hidden=true}
}
$("steps").onclick=e=>{
  const b=e.target.closest("[data-step]");
  if(b){renderStep(Number(b.dataset.step));$("steps").children[step].focus({preventScroll:true})}
};
$("filters").onclick=e=>{
  const b=e.target.closest("[data-version]");
  if(b){filter=b.dataset.version;renderEvents()}
};
$("next").onclick=()=>{filter="";renderStep((step+1)%6)};
$("back").onclick=()=>{filter="";renderStep(step-1)};
const saved = $("savedReplay");
if(saved){
  $("again").hidden=true;
  $("labTab").hidden=true;
  $("waiting").hidden=true;
  $("loaded").hidden=false;
  replay=JSON.parse(saved.textContent);
  $("guideTab").textContent="离线回放";
  renderStep(0);
}else{
  $("again").onclick=run;
}

let view, scope, selected="", busy=false;
function renderTimeline(){
  const record=view.memories.find(m=>m.id===selected);
  $("selected").textContent=selected ? (record?.predicate || "已删除")+" · "+selected.slice(0,12) : "全部可见记录 · 北京时间";
  $("timeline").innerHTML=timeline(view.events,view.memories,selected);
  $("timeline").scrollTop=0;
}
function renderLab(){
  $("engine").textContent=(view.backend.startsWith("lexical_hash")?"离线哈希向量":view.backend)+" · "+view.ann.toUpperCase()+
    " · "+(view.qa?"本地问答已启用":"证据检索模式");
  $("count").textContent=view.memories.length+" 条可见记忆";
  $("scopeNote").textContent=`当前：${scope.user_id} / ${scope.session_id} · 快照 #${view.seq} · 历史查询取北京时间当日结束时`;
  $("generate").disabled=!view.qa;
  $("generate").title=view.qa?"":"启动语义与问答演示后可用";
  $("records").innerHTML=view.memories.slice().reverse().map(m=>`
    <div class="record"><div><strong>${escapeText(m.content || "压缩归档")}</strong> ${badge(m)}
    ${small([kind[m.kind],m.subject,m.predicate,m.object].filter(Boolean).join(" · "))}
    ${small(`V${m.version} · ${local(m.valid_from)} 至 ${m.valid_to?local(m.valid_to):"长期"} · 访问 ${m.access_count} 次 · ${m.shared?"共享":"私有"}${m.protected?" · 保护":""}`)}
    </div><div class="tools"><button data-trace="${m.id}">时间线</button>
    ${m.status==="archived"?`<button data-restore="${m.id}">恢复</button>`:""}
    <button data-delete="${m.id}">删除</button></div></div>`).join("") || small("当前会话暂无记忆。写入一条通知，或载入示例。");
  renderTimeline();
}
function showResult(action,data){
  $("result").hidden=false;
  $("raw").textContent=JSON.stringify(data,(key,value)=>key==="embedding"?undefined:value,2);
  const r=data.retrieval || data;
  if(action==="query" || action==="answer"){
    $("message").innerHTML=(data.answer?`<blockquote>${escapeText(data.answer)}</blockquote>`:"")+
      small(`命中 ${r.memories.length} 条 · 快照 #${r.snapshot_seq} · ${r.used_tokens} / ${r.token_budget} ${r.tokenizer?"词元":"字节"} · ${r.latency_ms.toFixed(2)} ms`)+
      r.memories.map((m,i)=>`<blockquote><b>M${i+1} · V${m.version}</b>　${escapeText(m.content)}
        ${small(`来源：${m.sources.join("、")} · ${m.routes.map(x=>routes[x]).join(" / ")} · 排序分 ${m.score.toFixed(3)}`)}</blockquote>`).join("");
  }else if(action==="write"){
    $("message").textContent=data.results.map(r=>(eventNames[r.action]||r.action)+" · "+r.memory.content).join("；");
  }else if(action==="maintain"){
    $("message").textContent=`本次归档 ${data.archived} 条，新增摘要 ${data.summaries.length} 条，剩余活跃 ${data.active_remaining} 条。`;
  }else{
    $("message").textContent={demo:"示例已载入。试试检索“数据结构老师办公室”。",delete:"已删除所选记忆。",
      restore:"已恢复，状态："+(state[data.memory?.status]||"")}[action];
  }
}
function dirty(){
  return !scope || val("user")!==scope.user_id || val("session")!==scope.session_id;
}
function syncButtons(){
  $("operations").disabled=busy || dirty();
  $("seed").disabled=busy || dirty();
  for(const el of $("scope").elements) if(el.id!=="seed") el.disabled=busy;
}
async function doAction(action,body={}){
  if(busy || (action && dirty())) return;
  busy=true;
  syncButtons();
  $("error").hidden=true;
  try{
    const target={user_id:val("user"),session_id:val("session")};
    if(!target.user_id || !target.session_id) throw new Error("请填写用户与会话。");
    if(action){
      const result=await api(action,{...body,...target});
      showResult(action,result);
      if(action==="write") $("writeText").value="";
      if(action==="restore" || action==="delete") selected=body.memory_id;
      else selected="";
    }else{
      $("result").hidden=true;
      selected="";
      if(dirty()){
        $("write").reset();$("query").reset();$("records").replaceChildren();
        $("timeline").replaceChildren();$("stats").textContent="";$("count").textContent="";
      }
    }
    const params=new URLSearchParams({user:target.user_id,session:target.session_id});
    const [snapshot,stats]=await Promise.all([api("view?"+params),api("stats")]);
    scope=target;
    view=snapshot;
    delete stats.index_ids;
    $("stats").textContent=JSON.stringify(stats,null,2);
    renderLab();
    if(action) $("result").scrollIntoView({block:"nearest"});
  }catch(e){showError(e)}
  finally{busy=false;syncButtons()}
}
$("scope").oninput=syncButtons;
$("scope").onsubmit=e=>{e.preventDefault();doAction()};
$("seed").onclick=()=>doAction("demo");
$("write").onsubmit=e=>{
  e.preventDefault();doAction("write",{text:val("writeText"),shared:$("shared").checked});
};
$("query").onsubmit=e=>{
  e.preventDefault();
  const data={text:val("queryText"),token_budget:Number(val("budget")),include_archived:$("archived").checked};
  if(val("asof")) data.as_of=val("asof")+"T23:59:59.999999+08:00";
  doAction(e.submitter?.id==="generate"?"answer":"query",data);
};
$("limit").onclick=()=>{
  if($("capacity").reportValidity()) doAction("maintain",{max_active:Number(val("capacity")),enable_time:false,enable_conflict:false});
};
$("conflicts").onclick=()=>doAction("maintain",{enable_time:false,enable_capacity:false});
$("summary").onclick=()=>doAction("maintain",{consolidate:true,enable_time:false,enable_capacity:false,enable_conflict:false});
$("records").onclick=e=>{
  const {trace,restore,delete:id}=e.target.dataset;
  if(trace){
    selected=trace;renderTimeline();$("selected").scrollIntoView({block:"center"});
  }else if(restore) doAction("restore",{memory_id:restore});
  else if(id && confirm("确认删除这条记忆及其派生摘要？")) doAction("delete",{memory_id:id});
};
$("all").onclick=()=>{selected="";renderTimeline()};
function switchTab(lab){
  $("labTab").setAttribute("aria-pressed",String(lab));
  $("guideTab").setAttribute("aria-pressed",String(!lab));
  $("guide").hidden=lab;
  $("lab").hidden=!lab;
  $("error").hidden=true;
  if(lab && !scope) doAction();
}
$("labTab").onclick=()=>switchTab(true);
$("guideTab").onclick=()=>switchTab(false);
if(!saved) run();
