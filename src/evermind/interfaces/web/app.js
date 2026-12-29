"use strict";

// Private source text is only inserted as text nodes. No Markdown renderer, URL or file loader.
const $ = (selector) => document.querySelector(selector);
const view = $("#view");
const token = $('meta[name="evermind"]').content;
const modal = $("#detail");
const names = {ask:"知识问答", library:"资料库", study:"学习回顾", practice:"模拟面试",
  alerts:"收件箱", projects:"项目任务"};
const routing = {single:"单路检索",fixed_team:"固定团队",independent_projects:"按项目分工",
  independent_channels:"本地与公开资料分工",budget_fallback:"预算内简化分工"};
const stages = {plan:"规划检索", clarify:"确认范围", steer:"调整问题", collect:"查找原文", review:"复核证据", replan:"调整检索", publish:"交付结果"};
const roles = {bm25:"关键词检索",vector:"向量检索",hybrid:"混合检索",reviewer:"引用复核",public:"公开订阅"};
const kinds = {note:"笔记",pdf:"PDF",chat:"对话",git:"提交",public:"公开订阅"};
const statuses = {todo:"待办",doing:"进行中",blocked:"阻塞",done:"已完成"};
let overview, section, alertTimer, generation = 0;

function el(tag, cls, ...parts) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  node.append(...parts.filter(item=>item != null && item !== false));
  return node;
}

function icon(key) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns,"svg");
  const use = document.createElementNS(ns,"use");
  use.setAttribute("href","#"+key);
  svg.append(use);
  svg.setAttribute("aria-hidden","true");
  return svg;
}

async function api(action, params={}) {
  const response = await fetch("/api", {method:"POST", headers:{
    "X-EverMind":token, "Content-Type":"application/json"
  }, body:JSON.stringify({...params,action})});
  if (response.status===403) throw Error("本地服务已重新启动，请刷新页面。");
  if (response.status===413) throw Error("内容过长，请缩短后重试。");
  const payload = await response.json();
  if (!response.ok) throw Error(payload.error || "未能完成请求");
  return payload.data;
}

function announce(msg) {
  const place = modal.open ? $("#details") : $("#toast");
  if (modal.open) {
    place.prepend(el("p","error",msg));
    return;
  }
  clearTimeout(alertTimer);
  place.textContent = msg;
  place.hidden=false;
  alertTimer=setTimeout(()=>place.hidden=true,5000);
}

async function busy(button, task) {
  if (button?.disabled) return;
  const old=button ? [...button.childNodes] : [];
  if (button) { button.disabled=true; button.textContent="处理中…"; }
  try { await task(); } catch (error) { announce(error.message); }
  finally { if (button) { button.replaceChildren(...old); button.disabled=false; } }
}

function btn(text, click, cls="secondary") {
  const b=el("button",cls,text);
  b.type="button";
  b.onclick=()=>busy(b,click);
  return b;
}

function form(cls, fields, label, onSubmit) {
  const b=el("button","",label);
  b.type="submit";
  const f=el("form",cls,...fields,b);
  f.addEventListener("submit",event=>{
    event.preventDefault();
    if (!f.reportValidity()) return;
    const data=Object.fromEntries(new FormData(f));
    busy(b,()=>onSubmit(data));
  });
  return f;
}

function field(name,label,options={}) {
  const input=el(options.rows?"textarea":"input");
  Object.assign(input,{name,placeholder:label,maxLength:120},options);
  input.setAttribute("aria-label",label);
  if (input.type==="date") input.removeAttribute("maxlength");
  return input;
}

function select(name,label,choices) {
  const box=el("select");
  box.name=name;
  box.setAttribute("aria-label",label);
  for (const [value,title] of choices) {
    const option=el("option","",title);
    option.value=value;
    box.append(option);
  }
  return box;
}

function sourcePicker() {
  return select("source","选择资料来源",[["","全部资料"],...overview.sources.map(
    s=>[s.source_id,s.title || s.source])]);
}

function openDetail(...children) {
  $("#details").replaceChildren(...children);
  if (!modal.open) modal.showModal();
}

async function showRef(ref) {
  const source=await api("reference",{ref});
  if (!source) return announce("该资料可能已更新或移除，请重新查证。");
  openDetail(el("h2","",source.title || source.source),
    el("small","",source.source+" · "+source.locator+" · "+source.day),
    el("p","prose",source.text),el("small","",source.ref));
}

const column=(...items)=>el("section","column",...items);
const inline=(...items)=>el("div","inline",...items);
const panel=(...items)=>el("section","panel",...items);
const pill=(text,warm=false)=>el("span",warm?"pill warm":"pill",text);
const intro=(title,copy)=>el("div","intro",el("h1","",title),el("p","muted",copy));
const heading=(ico,title,right)=>el("div","section",el("h2","",icon(ico),title),right);
const empty=(ico,title,hint)=>el("div","empty",icon(ico),title,hint && el("small","",hint));
const meta=(...parts)=>el("small","",parts.filter(Boolean).join(" · "));
const excerpt=(str,length=130)=>str.length>length ? str.slice(0,length)+"…" : str;
function link(key,text=names[key]) {
  const a=el("a","ghost",text+" →");
  a.href="#"+key;
  return a;
}
function row(title,note,click,ico="") {
  const button=btn(el("span","",el("strong","",title),note && el("small","",note)),click,"row");
  if (ico) button.prepend(icon(ico));
  button.append(icon("arrow"));
  return button;
}

function details(label,...items) {
  return el("details","",el("summary","",label),...items);
}

function quote(c,index) {
  return el("section","quote",row((index+1)+" · "+(c.title || c.source),
    [c.locator,c.day].join(" · "),()=>showRef(c.ref)),el("p","",c.quote || excerpt(c.text,210)));
}

function badge(count) {
  $("#unread").textContent=count ? String(count) : "";
}

// The web page only reads the local inbox. It cannot initiate a feed refresh.
let newest=null, checking=false;
async function checkInbox() {
  if (!overview || checking || document.hidden || modal.open) return;
  checking=true;
  try {
    const before=newest, ticket=generation;
    const current=await api("unread");
    if (ticket!==generation || before!==newest || modal.open) return;
    const added=current.latest && current.latest!==newest && current.count>=overview.unread;
    const changed=current.count!==overview.unread || current.latest!==newest;
    newest=current.latest;
    overview.unread=current.count;
    badge(current.count);
    if (added) announce("收件箱有新的重要提醒");
    if (changed && section==="alerts") await route();
  } catch {
    // An unavailable local service will be retried without replacing an unsent draft.
  } finally { checking=false; }
}

async function refresh() {
  overview=await api("overview");
  newest=overview.alerts[0]?.alert_id || null;
  badge(overview.unread);
  $("#day").textContent=new Date(overview.day+"T12:00:00").toLocaleDateString(
    "zh-CN",{month:"long",day:"numeric",weekday:"long"});
}

async function experiencesPanel() {
  const entries=await api("experiences");
  const unknown=overview.history.filter(r=>r.quality==="unknown" && !r.stop_reason && !r.experience);
  const corrections=overview.history.filter(r=>r.quality==="extractive"&&!r.experience)
    .flatMap(r=>r.citations.filter(c=>["note","pdf"].includes(c.kind)).map(c=>({r,c})));
  const parts=[el("h2","","术语经验"),el("p","muted",
    "先问英文缩写，再用中文全称纠正。只有原检索缺证，才会用已批准的术语补查一次。")];
  if (unknown.length && corrections.length) {
    const miss=select("miss","第一次未找到的提问",unknown.map(r=>[r.id,excerpt(r.question,40)]));
    const fix=select("index","随后成功的提问和原文",corrections.map(({r,c},i)=>
      [String(i),excerpt(r.question,24)+" · "+excerpt(c.quote,40)]));
    const preview=el("p","prose",corrections[0].c.quote);
    fix.onchange=()=>{preview.textContent=corrections[Number(fix.value)].c.quote;};
    parts.push(details("从最近的提问建立候选",form("column",[
      meta("未找到的提问"),miss,meta("随后命中的原文"),fix,preview
    ],"保存为待验证候选",async data=>{
      const {r,c}=corrections[Number(data.index)];
      await api("propose_experience",{miss:data.miss,fix:r.id,proof:c.ref});
      await experiencesPanel();
    })));
  } else parts.push(meta("近期还没有一组缺证和纠正记录。可用按需分工、不限来源的本地问答产生示例。"));
  for (const x of entries) {
    const name="v"+x.id+" · "+x.topic.toUpperCase()+" → "+x.target;
    const info=el("section","quote",inline(el("strong","",name),
      pill(x.active?"已启用":x.passed?"待批准":x.scores?"未通过":"待验证",!x.active)),
      btn("核对纠正原文",()=>showRef(x.proof),"ghost"));
    if (x.scores) {
      for (const s of x.scores) {
        const positive=s.case==="positive";
        const label=(positive?"正例":"反例")+" · 原策略"+(s.before?"通过":"未通过")+
          " → 候选"+(s.after?"通过":"未通过");
        info.append(btn(label,()=>showRef(positive?x.positive:x.negative),"ghost"));
      }
    }
    if (!x.active) {
      const instructions=meta("在资料库查看原文，复制底部的引用编号。请选两份纠正时未查到的独立资料。");
      info.append(details("对照验证",form("column",[instructions,
        field("positive","正例，应该命中的引用编号",{required:true}),
        field("negative","反例，不该命中的资料引用编号",{required:true})
      ],"运行正反例",async data=>{
        await api("test_experience",{id:x.id,...data});
        await experiencesPanel();
      })));
    }
    const change=(operation,label)=>btn(label,async()=>{
      if (!window.confirm("确认"+label+"「"+name+"」？")) return;
      await api("change_experience",{id:x.id,operation,confirmed:true});
      await refresh();
      await experiencesPanel();
    },"secondary");
    info.append(inline(x.active && change("disable","停用"),x.active && change("rollback","回滚"),
      !x.active && x.passed && change("enable","批准启用"),change("remove","移除")));
    parts.push(info);
  }
  openDetail(...parts);
}

function askPage() {
  const input=field("question","想查证哪段笔记、哪次讨论或技术决策？",
                    {rows:3,required:true,maxLength:700});
  const scope=sourcePicker();
  const mode=select("mode","查证方式",[["auto","按需分工"],["single","单路检索"],["team","固定团队"]]);
  const deep=field("deep","同时检索已缓存的公开订阅",{type:"checkbox"});
  deep.onchange=()=>{ scope.disabled=deep.checked; if (deep.checked) scope.value=""; };
  const send=el("button","", "提问",icon("arrow"));
  const composer=el("form","composer",input,el("div","between",
    inline(scope,mode,el("label","label",deep,"含公开订阅")),send));
  send.type="submit";
  input.onkeydown=e=>{
    if (e.key==="Enter" && (e.metaKey || e.ctrlKey) && !e.isComposing) {
      e.preventDefault(); composer.requestSubmit();
    }
  };
  const hero=el("section","hero",el("div","",el("h1","","今天，想弄懂什么？"),
    el("p","","从自己的资料中找答案，逐条核对原文。")),composer);
  const results=column(), history=panel(), side=column();
  const layout=el("div","layout",column(results,history),side);
  view.replaceChildren(hero,layout);
  results.hidden=true;
  function renderHistory() {
    history.replaceChildren(heading("clock","最近提问",pill(overview.history.length+" 条")));
    for (const r of overview.history) {
      history.append(row(excerpt(r.question,88),r.day+" · "+(r.clarification?"等你选择项目":(r.citations?.length || 0)+" 条引用"),
        ()=>answer(r),"message"));
    }
    if (!overview.history.length) {
      history.append(empty("message","你的提问会保存在这里","按 Ctrl + Enter 快速提交"));
    }
  }
  function answer(r) {
    const citations=r.citations || [];
    const report=panel(heading("message","查证结果",
      btn("收起",()=>{results.replaceChildren();results.hidden=true;},"ghost")),
      el("h3","",r.question));
    if (r.clarification) {
      const resolve=async (choice)=>{
        const updated=await api("resolve",{run:r.id,clarify:choice,decline:!choice});
        await refresh();
        renderHistory();
        answer(updated);
      };
      report.append(el("p","prose",r.clarification.options.length ? r.clarification.question :
        "候选资料已经撤回。可以跳过，或重新提问。"),
        inline(...r.clarification.options.map(p=>btn(p,()=>resolve(p))),
          btn("跳过",()=>resolve(""),"ghost")));
    } else if (r.answer) {
      const prose=r.answer.split("\n").filter(line=>!line.startsWith("[")&&!line.startsWith("  ·")).join("\n");
      report.append(el("p","prose",prose));
    } else { report.append(meta("任务尚未完成",r.status)); }
    if (citations.length) report.append(...citations.map(quote));
    const pendingRefs=[...new Set((r.findings||[]).flatMap(f=>f.pending||[]))];
    if (pendingRefs.length) report.append(details("另有未实测记录，不能作为数值依据",
      ...pendingRefs.map((ref,n)=>btn("查阅第 "+(n+1)+" 条原文",()=>showRef(ref),"ghost"))));
    const trace=btn("查看协作过程",async()=>{
      const steps=await api("trace",{run:r.id});
      const lines=steps.map((s,n)=>{
        const badges=(s.roles||[]).map(part=>{
          if (typeof part==="string") return pill(roles[part] || part);
          const count=part.refs?.length || 0;
          return pill((roles[part.role]||part.role)+" · "+(part.status==="failed"?"失败":count+" 条"));
        });
        return el("section","quote",el("h3","",(n+1)+"   "+(stages[s.node] || s.node)),
          badges.length?inline(...badges):null,
          meta(s.strategy && routing[s.strategy],s.ambiguous_projects && "待确认 "+s.ambiguous_projects+" 个项目",
            s.node==="clarify" && (s.answered?"已选定":"跳过"),
            s.experience && "使用经验 v"+s.experience+" 补查",
            s.checks?.length && "已核验 "+s.checks.length+" 项",
            Number.isInteger(s.verified_refs) && "有效引用 "+s.verified_refs+" 条",
            Number.isInteger(s.reserved) && "已预留 "+s.reserved+" 次工具调用"));
      });
      openDetail(el("h2","","本地协作过程"),meta("角色由本地规则模拟，没有调用云端模型"),...lines);
    },"ghost");
    report.append(el("div","between",meta(routing[r.strategy] || "模拟角色",r.day,"工具预算已预留 "+r.reserved+" / "+r.tool_budget),trace));
    results.hidden=false;
    results.replaceChildren(report);
    report.scrollIntoView({block:"nearest"});
  }
  composer.onsubmit=e=>{
    e.preventDefault();
    if (!input.value.trim()) return input.focus();
    busy(send,async()=>{
      const question=input.value;
      const response=await api("ask",{question,deep:deep.checked,source:scope.value,mode:mode.value});
      if (input.value===question) input.value="";
      answer(response);
      await refresh();
      renderHistory();
    });
  };
  renderHistory();
  const sources=panel(heading("book","资料库",link("library","浏览")));
  const count=overview.sources.reduce((sum,s)=>sum+s.count,0);
  sources.append(meta(overview.sources.length+" 份资料",count+" 段可引用原文"));
  for (const doc of overview.sources.slice(0,3)) {
    sources.append(row(doc.title||doc.source,(kinds[doc.kind]||doc.kind)+" · "+doc.count+" 段",()=>{
      scope.value=doc.source_id; scope.disabled=false; deep.checked=false; input.focus();
    },"doc"));
  }
  if (!overview.sources.length) sources.append(
    el("p","muted","首次使用？在终端导入一份学习笔记，再回来查证。"));
  const todo=panel(heading("sun","今日关注",link("study","复盘")));
  const pending=overview.tasks.length+overview.alerts.length;
  for (const task of overview.tasks) todo.append(
    row(task.title,task.project+" · "+statuses[task.status],()=>location.hash="projects","folder"));
  for (const alert of overview.alerts) todo.append(
    row(alert.title,alert.reason,()=>location.hash="alerts","tray"));
  if (!pending) todo.append(meta("暂无到期任务和未读提醒"));
  const experiences=panel(heading("message","术语经验",btn("管理",async()=>{
    await experiencesPanel();
    modal.addEventListener("close",()=>{renderHistory();results.hidden=true;},{once:true});
  },"ghost")),meta("从一次纠正中学习缩写，先验证再启用。"));
  side.append(sources,todo,experiences);
}

async function libraryPage() {
  const list=column(), picker=sourcePicker(), query=field("query","搜索关键词或原文",{maxLength:300});
  const run=async()=>{
    const hits=await api("library",{query:query.value,source:picker.value});
    list.replaceChildren(heading("doc","资料片段",meta("最多显示 80 条")),
      ...hits.map(quote));
    if (!hits.length) list.append(empty("book","没有找到对应资料","尝试其他关键词或更换资料来源"));
  };
  const search=form("inputs",[query,picker],"查找",run);
  picker.onchange=()=>busy(search.querySelector("button"),run);
  view.replaceChildren(intro("资料库","检索已授权的资料，点开条目追溯原文。"),panel(search),list);
  if (!overview.sources.length) list.append(empty("book","还没有导入资料","请使用命令行授权导入笔记、PDF 或聊天导出。"));
  else await run();
}

async function studyPage() {
  const day=field("day","回顾日期",{type:"date",value:overview.day,required:true});
  const corrected=field("corrected","按今天所知重看",{type:"checkbox"});
  const list=column();
  async function run() {
    const data=await api("review",{day:day.value,corrected:corrected.checked});
    const events=data.events;
    const counts=new Map();
    for (const e of events) counts.set(e.category,(counts.get(e.category)||0)+1);
    const summary=panel(heading("sun","学习摘要",meta(day.value)),
      inline(...[...counts].map(([k,v])=>pill(k+" · "+v))));
    const advice=data.report.split("## 证据边界与复习建议").at(-1).trim();
    summary.append(el("p","prose",advice),details("查看完整学习报告",el("pre","",data.report)));
    if (corrected.checked) {
      const comparison=data.report.split("\n\n").filter(line=>line.includes(" → 修订后 ") ||
        line==="当天有效的内置偏好没有后续修订。");
      if (comparison.length) summary.append(el("section","quote",el("strong","","偏好修订对照"),
        ...comparison.map(line=>el("p","",line))));
    }
    list.replaceChildren(summary);
    if (events.length) list.append(heading("clock","学习记录",meta(events.length+" 条")));
    for (const e of events) {
      list.append(el("section","quote",inline(pill(e.category),meta(e.source,e.locator)),
        el("p","",excerpt(e.text,250)),btn("查看记录",()=>{
          if (/^(run-|practice-|interview-)/.test(e.ref))
            return openDetail(el("h2","",e.category),meta(e.source,e.day),el("p","prose",e.text));
          return showRef(e.ref);
        },"ghost")));
    }
  }
  const filter=form("inputs",[day,el("label","label",corrected,"包含后续修订")],"查看",run);
  const pref=select("key","学习偏好",[["goal","目标"],["role","岗位"],["project","项目"],
    ["focus","重点"],["detail","详略"]]);
  const preference=form("column",[
    inline(pref,field("value","偏好内容",{required:true,maxLength:120})),
    inline(el("label","column",meta("生效日"),field("effective","生效日",{type:"date",value:overview.day})),
      el("label","column",meta("截止日（不含，可选）"),field("until","首个无效日",{type:"date"}))),
    field("reason","这次为什么变更？（可选）",{maxLength:240}),
    meta("详略仅填写 brief、normal 或 full。旧版本保留，未填截止日会避开已登记的后续变更。")
  ],"登记新版本",async data=>{
    const item=await api("preference",data);
    preference.reset();
    announce("已登记 v"+item.version+"，从 "+item.valid_from+" 生效"+(item.valid_until?"，截至 "+item.valid_until+" 前":""));
    await run();
  });
  const compare=btn("对照所选日期",async()=>{
    const record=await api("compare_preference",{key:pref.value,day:day.value});
    const point=(label,item)=>el("section","quote",el("strong","",label),
      el("p","",item?.value || (item?"已撤销":"未登记")),
      item && meta("v"+item.version,item.day+" 登记",item.valid_from+" 生效",item.reason));
    openDetail(el("h2","",pref.selectedOptions[0].textContent+" · "+day.value),
      point("当时已知",record.then),point("今天回看",record.revised));
  },"ghost");
  const log=form("inputs",[field("action_text","记录一次实际操作",{required:true,maxLength:800}),
    field("result","操作结果",{required:true,maxLength:800}),
    select("status","记录类型",[["practice","实践"],["pass","自报验证通过"],["fail","自报验证失败"]])],
    "保存记录",async data=>{
      await api("record",{...data,day:day.value});
      log.reset();
      await run();
    });
  view.replaceChildren(el("div","between",intro("学习回顾","按日期回看笔记、讨论、操作和验证记录。"),filter),
    panel(details("登记一次实践",log),details("学习偏好与补录",compare,preference)),list);
  await run();
}

async function practicePage() {
  const out=column(), history=panel(), editor=column();
  async function load() {
    const entries=await api("practice");
    history.replaceChildren(heading("clock","最近练习"));
    if (!entries.length) history.append(empty("mic","还没有练习记录","完成第一题后在此回顾"));
    for (const record of entries) {
      history.append(row(record.topic,record.asked_on+" · "+(record.conflict?"依据有冲突":
        record.score==null?"待作答":"覆盖 "+record.score+"%"),
        async()=>present(await api("result",{id:record.id}))));
    }
  }
  const launch=form("inputs",[field("topic","主题，如 Agent 或 RAG"),
    field("role","目标岗位（可选）"), field("project","项目（可选）")],"开始练习",
    async data=>{present(await api("start",data)); await load();});
  editor.append(panel(heading("mic","选择练习方向"),launch,meta("留空时会参考已有资料和薄弱项。")));
  function present(item) {
    const box=panel(inline(pill(item.topic),meta(item.selection,item.role)),el("h2","",item.question));
    if (item.score==null) {
      const input=field("answer","先凭记忆回答，再对照原文…",{rows:7,required:true,maxLength:6000});
      const submit=form("column",[input],"提交作答",async ({answer})=>{
        const result=await api("answer",{id:item.id,answer});
        present({...item,...result,answer}); await load();
      });
      box.append(submit);
    } else {
      const controls=inline(btn("核对原文",()=>showRef(item.ref),"ghost"));
      if (!item.followup) {
        for (const [key,label] of [["followup","继续追问"],["retake","复测原题"]]) {
          controls.append(btn(label,async()=>{present(await api(key,{id:item.id}));await load();}));
        }
      }
      box.append(el("p","prose",item.answer),el("strong","score",item.score+"%",
        meta(item.basis,item.delta!=null?"比上次 "+(item.delta>0?"+":"")+item.delta+" 个百分点":"")),
        el("p","muted",item.feedback),
        inline(...item.matched.map(t=>pill("已覆盖 "+t)),...item.missing.map(t=>pill("待补充 "+t,true))),
        el("section","quote",el("p","",item.evidence)),controls);
    }
    out.replaceChildren(box);
    box.scrollIntoView({block:"nearest"});
  }
  view.replaceChildren(intro("模拟面试","用自己的笔记出题。分数表示要点覆盖率，不能替代语义判断。"),
    el("div","layout",column(editor,out),history));
  await load();
}

async function attentionPanel() {
  const {stats:s,samples}=await api("attention");
  const names={now:"及时提醒",digest:"收入日报",quiet:"只供检索"};
  const active=s.mode==="apply";
  const parts=[el("h2","","提醒时机"),inline(pill(active?"已启用":"仅对照"),
    meta("已标注 "+s.labelled+" 条","与期望一致 "+s.matched+" 条","原策略 "+s.baseline+" 条")),
    el("p","prose",active?"后续条目按已验证的建议分流，仍遵守订阅关键词和静默时段。":
      "目前仍按关键词提醒。请告诉我哪些值得打扰你，也检查几条被建议静默的消息。"),
    meta("漏报 "+s.missed,"多余打扰 "+s.unnecessary,"可少打扰 "+s.saved)];
  if (active || s.eligible) {
    const mode=active?"shadow":"apply",label=active?"回到仅对照":"确认启用策略";
    parts.push(btn(label,async()=>{
      if (!window.confirm("确认"+label+"？只影响后续处理，已有提醒保留。")) return;
      await api("set_attention",{mode,confirmed:true});
      await attentionPanel();
    }));
  } else {
    parts.push(meta("启用前需正确识别急件和可降级项，不能有漏报，符合期望的条数不能低于原策略。"));
  }
  if (!samples.length) parts.push(empty("tray","还没有可抽查的记录","新同步的订阅将出现在这里。"));
  for (const item of samples) {
    const vote=(key,label)=>btn(label,async()=>{
      await api("label_attention",{id:item.id,expected:key});
      await attentionPanel();
    },key===item.expected?"":"secondary");
    parts.push(el("section","quote",inline(pill(names[item.advice]),meta(item.category,item.decided_on)),
      row(item.title,item.why,()=>showRef(item.ref)),
      meta("实际处理 "+names[item.actual],item.expected?"我的选择 "+names[item.expected]:"我希望怎样处理？"),
      inline(...Object.entries(names).map(([key,label])=>vote(key,label)),
        item.expected && vote("clear","清除"))));
  }
  openDetail(...parts);
}

async function alertsPage() {
  const list=column();
  async function run() {
    const data=await api("inbox");
    const unread=data.alerts.filter(a=>!a.read).length;
    newest=data.alerts.find(a=>!a.read)?.alert_id || null;
    overview.unread=unread;
    badge(unread);
    list.replaceChildren(panel(heading("doc","今日调研",pill(unread+" 条未读")),
      details("查看公开订阅摘要",el("pre","",data.report)),
      el("div","between",meta("抽查及时提醒、日报和未推送的条目。"),
        btn("评估提醒时机",attentionPanel,"ghost"))));
    if (!data.alerts.length) list.append(empty("tray","暂时没有提醒","仅展示已订阅、命中关键词且不在静默期的更新。"));
    for (const item of data.alerts) {
      const controls=inline(pill(item.category),meta(item.day,item.reason));
      const box=panel(el("div","between",controls,item.read ? meta("已读") :
        btn("标为已读",async()=>{await api("read",{alert_id:item.alert_id});await run();})),
        el("h2","",item.title),el("p","prose",item.summary),meta(item.source,item.url));
      list.append(box);
    }
  }
  view.replaceChildren(intro("收件箱","只查看已同步到本机的公开更新。订阅和刷新由命令行管理。"),list);
  await run();
}

async function projectsPage() {
  const list=panel(),out=column();
  const create=form("inputs",[field("name","项目名称",{required:true}),
    field("goal","项目目标",{required:true,maxLength:800})],"新建项目",
    async data=>{const p=await api("create",data); create.reset(); await load(p.name);});
  async function load(current) {
    const entries=await api("projects");
    list.replaceChildren(heading("folder","项目列表",pill(String(entries.length))));
    if (!entries.length) {
      out.replaceChildren(empty("folder","创建一个要持续跟进的项目","在这里记录目标、任务和决策。"));
      return;
    }
    for (const p of entries) {
      list.append(row(p.name,p.done+" / "+p.total+" 已完成 · "+p.blocked+" 阻塞",()=>load(p.name)));
    }
    const name=current || entries[0].name;
    const project=await api("project",{name});
    const add=form("inputs",[field("title","添加任务",{required:true,maxLength:600}),
      field("due","截止日期",{type:"date"})],"添加",async data=>{
        await api("task",{name,...data}); await load(name);
      });
    const board=panel(el("h2","",name),el("p","muted",project.goal),add);
    for (const task of project.tasks) {
      const status=select("status","任务状态",Object.entries(statuses));
      status.value=task.status;
      const note=field("note","补充说明或阻塞原因",{value:task.note,maxLength:500});
      const change=form("inputs",[status,note],"保存",async data=>{
        await api("update",{id:task.id,...data}); await load(name);
      });
      board.append(details(statuses[task.status]+" · "+task.title+(task.due?" · "+task.due:""),change));
    }
    const decision=form("inputs",[field("content","本次决定及原因",{required:true,maxLength:1000})],
      "记录",async data=>{await api("decision",{name,...data});await load(name);});
    out.replaceChildren(board,panel(heading("doc","项目决策"),decision,
      ...project.decisions.reverse().map(d=>el("div","quote",el("p","",d.content),meta(d.created_at)))));
  }
  view.replaceChildren(intro("项目任务","随时回到上一次决定，继续处理尚未完成的事项。"),
    panel(create),el("div","layout",out,list));
  await load();
}

const pages={ask:askPage,library:libraryPage,study:studyPage,practice:practicePage,
  alerts:alertsPage,projects:projectsPage};

async function route() {
  const ticket=++generation;
  modal.close();
  const hash=location.hash.slice(1);
  section=Object.hasOwn(pages,hash)?hash:"ask";
  document.title=names[section]+" · EverMind";
  $("#section").textContent=names[section];
  for (const entry of document.querySelectorAll("nav a")) {
    if (entry.hash==="#"+section) entry.setAttribute("aria-current","page");
    else entry.removeAttribute("aria-current");
  }
  try {
    await refresh();
    if (ticket!==generation) return;
    await pages[section]();
  } catch (error) {
    if (ticket===generation)
      view.replaceChildren(panel(el("h2","","工作区暂时无法打开"),el("p","muted",error.message),btn("重试",route)));
  }
}

window.addEventListener("hashchange",route);
document.addEventListener("visibilitychange",checkInbox);
setInterval(checkInbox,15000);
window.addEventListener("keydown",event=>{
  if (event.key==="/" && !modal.open && !/^(INPUT|TEXTAREA|SELECT)$/.test(event.target.tagName)) {
    const field=view.querySelector("textarea,input");
    if (field) {event.preventDefault(); field.focus();}
  }
});
route();
