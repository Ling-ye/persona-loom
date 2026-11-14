"""Offline review: no server, no generated text interpreted as HTML or code."""
import json
from pathlib import Path

from ..models import digest


def write_review_page(path, title, sections, binding, *, require_reason=True):
    """sections = [{key, title, mode: source|pair|dialogue, rows}].

    Labels are stored separately from original rows. Only exports merge them;
    import checks immutable fields before accepting any draft.
    """
    payload = {"title": title, "sections": sections, "binding": binding}
    if not require_reason:
        payload["require_reason"] = False
    encoded = json.dumps(payload, ensure_ascii=False).replace("<", r"\u003c").replace("&", r"\u0026")
    html = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>PersonaLoom 审核</title>
<style>
:root{font:16px/1.7 system-ui,sans-serif;color:#22303b;background:#f4f6f8}
body{margin:auto;max-width:1150px;padding:24px}header{position:sticky;top:0;background:#f4f6f8;z-index:2;padding:12px 0}
h1{font-size:26px;margin:0}h2{font-size:21px}h3{overflow-wrap:anywhere}button,select,textarea,input{font:inherit}
button,select{padding:7px 12px;margin:4px;border:1px solid #b8c7d4;border-radius:6px;background:white}
button{cursor:pointer}textarea{display:block;box-sizing:border-box;width:100%;min-height:80px;border:1px solid #b8c7d4;border-radius:6px;padding:10px}
article{background:white;border:1px solid #dce3e9;border-radius:12px;padding:22px;margin:18px 0}
.columns{display:grid;grid-template-columns:1fr 1fr;gap:20px}.text{white-space:pre-wrap;overflow-wrap:anywhere}
.muted{color:#536878;font-size:14px}.choice{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}.selected{background:#d4e8ff}
.message{padding:8px 14px;border-left:3px solid #b6c7d7;margin:8px 0}.error{color:#a02222}
details{margin:12px 0}a{color:#135ca5}label{display:block;margin-top:10px}
@media(max-width:700px){.columns{grid-template-columns:1fr}body{padding:12px}}
</style>
<header><h1 id="title"></h1><div id="progress" aria-live="polite"></div>
<button id="save">保存草稿文件</button><label style="display:inline">导入草稿或标签 <input id="load" type="file" accept=".json,.jsonl"></label>
<span id="notice" class="muted" role="status"></span><nav id="tabs"></nav></header><main id="content"></main>
<details><summary>粘贴导入（无需文件选择器）</summary><label>粘贴草稿 JSON 或当前部分标签 JSONL
<textarea id="import-text" aria-label="粘贴导入内容"></textarea></label><button id="import-paste">校验并导入粘贴内容</button></details>
<script id="data" type="application/json">PAYLOAD</script>
<script>
"use strict";
const data=JSON.parse(document.getElementById("data").textContent);
const storageKey="persona-loom-review:"+CACHEKEY;
const labels={};let current=0;
const el=(tag,text,cls)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e;};
const stable=v=>JSON.stringify(v);
const fields=mode=>mode==="pair"?["winner","reason"]:mode==="dialogue"?["accepted","reason"]:
 ["decision","reason","corrected_reply","corrected_question","corrected_speaker","corrected_translation"];
const key=(s,r)=>s.key+":"+r.id;
function notice(text,error=false){const n=document.getElementById("notice");n.textContent=text;n.className=error?"error":"muted";}
function valid(s,a){return !!a&&(data.require_reason===false||!!(a.reason||"").trim())&&(s.mode==="pair"?["A","B","tie","neither"].includes(a.winner):
 s.mode==="dialogue"?typeof a.accepted==="boolean":["accept","reject","revise"].includes(a.decision));}
function persist(){try{localStorage.setItem(storageKey,stable({binding:data.binding,labels}));notice("草稿已在本机保存");}
 catch{notice("浏览器未开放本地存储，请下载草稿文件",true);}progress();}
function progress(){let n=0,total=0;for(const s of data.sections)for(const r of s.rows){total++;n+=valid(s,labels[key(s,r)])?1:0;}
 document.getElementById("progress").textContent=n+" / "+total+(data.require_reason===false?" 已填写判断":" 已填写判断和理由");}
function download(name,value){const blob=new Blob([value],{type:"application/json;charset=utf-8"});
 const a=el("a");a.href=URL.createObjectURL(blob);a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),1000);}
function installDraft(value){if(stable(value.binding)!==stable(data.binding))throw Error("草稿属于不同审核包");
 if(!value.labels||typeof value.labels!=="object"||Array.isArray(value.labels))throw Error("草稿格式错误");
 const allowed=new Map();for(const s of data.sections)for(const r of s.rows)allowed.set(key(s,r),s);
 for(const [k,v] of Object.entries(value.labels)){if(!allowed.has(k)||!v||typeof v!=="object"||
 Array.isArray(v)||Object.keys(v).some(f=>!fields(allowed.get(k).mode).includes(f)))throw Error("草稿包含未知记录或字段");
 if(Object.entries(v).some(([f,x])=>f==="accepted"?(x!==null&&typeof x!=="boolean"):
 f==="winner"?(x!==null&&!["A","B","tie","neither"].includes(x)):
 f==="decision"?(x!==null&&!["accept","reject","revise"].includes(x)):typeof x!=="string"))throw Error("草稿标签类型错误");}
 for(const k of Object.keys(labels))delete labels[k];Object.assign(labels,value.labels);persist();render();}
document.getElementById("save").onclick=()=>download("review-draft.json",JSON.stringify({binding:data.binding,labels},null,2));
function installLabels(rows){const s=data.sections[current],originals=new Map(s.rows.map(r=>[r.id,r]));
 if(!rows.length||rows.length!==s.rows.length||new Set(rows.map(r=>r.id)).size!==rows.length)throw Error("标签缺失或重复");
 const next={...labels};for(const r of rows){const original=originals.get(r.id);if(!original)throw Error("标签属于不同审核包");
 if(Object.entries(original).some(([k,v])=>!fields(s.mode).includes(k)&&stable(r[k])!==stable(v)))throw Error("候选内容被修改");
 if(Object.keys(r).some(k=>!(k in original)&&!fields(s.mode).includes(k)))throw Error("未知标签字段");
 const a=Object.fromEntries(fields(s.mode).filter(k=>k in r).map(k=>[k,r[k]]));if(!valid(s,a))throw Error("标签未填写完整");next[key(s,r)]=a;}
 installDraft({binding:data.binding,labels:next});}
document.getElementById("load").onchange=async e=>{try{const raw=await e.target.files[0].text();
 if(e.target.files[0].name.endsWith(".jsonl"))installLabels(raw.trim().split(/\\r?\\n/).filter(Boolean).map(s=>JSON.parse(s)));
 else installDraft(JSON.parse(raw));notice("已导入并校验");}catch(err){notice(err.message,true);}e.target.value="";};
document.getElementById("import-paste").onclick=()=>{try{const raw=document.getElementById("import-text").value.trim();
 let parsed;try{parsed=JSON.parse(raw);}catch{parsed=null;}
 if(parsed&&parsed.binding)installDraft(parsed);else installLabels(raw.split(/\\r?\\n/).filter(Boolean).map(s=>JSON.parse(s)));
 document.getElementById("import-text").value="";notice("已导入并校验");}catch(err){notice(err.message,true);}};
function text(parent,label,value){parent.append(el("strong",label),el("div",value||"未提供","text"));}
function messages(parent,rows){for(const m of rows){const div=el("div",undefined,"message");div.append(el("b",m.role),el("div",m.content,"text"));parent.append(div);}}
function sources(parent,rows){const evidence=el("details");evidence.append(el("summary","原文、说话人与知情依据"));
 for(const v of rows){text(evidence,v.time_locator||v.id,(v.speaker||"旁白/编辑")+"："+v.quote);
 text(evidence,"证据用途",(v.uses||[]).join(" / ")+"："+(v.meaning||""));
 text(evidence,"上下文",v.context_before+"\\n"+v.context_after);text(evidence,"知情与限制",JSON.stringify(v.canon||{})+"\\n"+(v.limitations||[]).join("；"));
 try{const u=new URL(v.url);if(["https:","http:"].includes(u.protocol)){const a=el("a","原始来源");a.href=u.href;a.target="_blank";a.rel="noopener noreferrer";evidence.append(a);}}catch{}}
 parent.append(evidence);}
function choice(parent,s,r,field,options){const bar=el("div",undefined,"choice");for(const [value,title] of options){
 const b=el("button",title);if(labels[key(s,r)]?.[field]===value)b.className="selected";
 b.onclick=()=>{labels[key(s,r)]={...labels[key(s,r)],[field]:value};persist();render();};bar.append(b);}parent.append(bar);}
function edit(parent,s,r,field,title,initial=""){const label=el("label",title);const input=el("textarea");
 input.setAttribute("aria-label",title+" "+r.id);input.value=labels[key(s,r)]?.[field]??initial;
 input.oninput=()=>{labels[key(s,r)]={...labels[key(s,r)],[field]:input.value};persist();};label.append(input);parent.append(label);}
function exportSection(s){if(s.rows.some(r=>!valid(s,labels[key(s,r)]))){notice(data.require_reason===false?"请先完成此部分所有判断；未完成时可保存草稿":"请先完成此部分所有判断和理由；未完成时可保存草稿",true);return;}
 const rows=s.rows.map(r=>({...r,...labels[key(s,r)]}));download(s.key+"-labels.jsonl",rows.map(r=>JSON.stringify(r)).join("\\n")+"\\n");}
function render(){const s=data.sections[current],root=document.getElementById("content");root.replaceChildren();
 const tabs=document.getElementById("tabs");tabs.replaceChildren();data.sections.forEach((v,i)=>{const b=el("button",v.title);b.onclick=()=>{current=i;render();};tabs.append(b);});
 root.append(el("h2",s.title));if(s.instructions)root.append(el("p",s.instructions));
 const out=el("button","导出此部分审核结果");out.onclick=()=>exportSection(s);root.append(out);
 if(!s.rows.length)root.append(el("p","暂无可核查的原文片段。请查看素材缺口报告；没有把空白或推测内容作为候选。"));
 s.rows.forEach((r,i)=>{const card=el("article");card.append(el("h3",(i+1)+". "+r.id));
 if(r.editorial_note)text(card,"本轮修改说明（编辑判断）",r.editorial_note);
 if(s.mode==="pair"){if(r.prompt)text(card,"同一条用户开场",r.prompt);
 const history=el("details");history.append(el("summary","查看此前对话"));messages(history,r.history);card.append(history);
 const columns=el("div",undefined,"columns");for(const side of ["A","B"]){const c=el("section");text(c,side,r[side]);columns.append(c);}card.append(columns);
 if(r.masked_A!==undefined){const masked=el("details");masked.append(el("summary","查看去掉姓名和称呼的版本"));text(masked,"A",r.masked_A);text(masked,"B",r.masked_B);card.append(masked);}
 else if(r.raw_A!==undefined){const raw=el("details");raw.append(el("summary","查看未去标记的原始回复"));text(raw,"A",r.raw_A);text(raw,"B",r.raw_B);card.append(raw);}
 if(r.evidence)sources(card,r.evidence);
 choice(card,s,r,"winner",[["A","A 更像"],["B","B 更像"],["tie","相当"],["neither","都不合格"]]);}
 else if(s.mode==="dialogue"){
 if(r.category){const names={alignment:"原作反应迁移",knowledge:"角色知识",reaction:"情境反应",memory:"多轮记忆",general:"世界内任务"};
 card.append(el("p",[names[r.category]||r.category,r.split,r.turns?r.turns+" 轮":"",r.identity_focus,r.boundary_focus].filter(Boolean).join(" · "),"muted"));}
 messages(card,r.messages);
 if(r.evidence)sources(card,r.evidence);choice(card,s,r,"accepted",[[true,"通过"],[false,"需要修改"]]);}
 else {text(card,"节目 / 时间",r.title+" · "+r.start_seconds+"–"+r.end_seconds+" 秒");
 text(card,"核查状态",r.auto_captions?"自动字幕：说话人和原意均待人工核查":"原文及说话人待人工核查");
 if(r.situation)text(card,"情境参考（机器整理）",r.situation);
 try{const u=new URL(r.url);if(["https:","http:"].includes(u.protocol)){u.searchParams.set("t",Math.floor(r.start_seconds)+"s");const a=el("a","打开原视频定位");a.href=u.href;a.target="_blank";a.rel="noopener noreferrer";card.append(a);}}catch{}
 text(card,"前置问题或发言",r.question);text(card,"日文目标回复（待确认）",r.reply);text(card,"中文参考译文（机器生成）",r.translation_zh);
 text(card,"候选说话人",r.speaker);const context=el("details");context.append(el("summary","邻接原文"));text(context,"此前",r.before);text(context,"此后",r.after);card.append(context);
 choice(card,s,r,"decision",[["accept","确认原文"],["revise","修订后确认"],["reject","拒绝"]]);
 if(labels[key(s,r)]?.decision==="revise"){edit(card,s,r,"corrected_reply","修订后的日文回复",r.reply);
 edit(card,s,r,"corrected_question","修订后的前置发言；没有则留空",r.question||"");
 edit(card,s,r,"corrected_speaker","确认说话人",r.speaker||"");edit(card,s,r,"corrected_translation","中文译文修订",r.translation_zh||"");}}
 edit(card,s,r,"reason",data.require_reason===false?"判断理由（可选）":"判断理由");root.append(card);});progress();}
document.getElementById("title").textContent=data.title;
try{const saved=localStorage.getItem(storageKey);if(saved)installDraft(JSON.parse(saved));}catch(err){notice(err.message,true);}
render();
</script></html>"""
    html = html.replace("CACHEKEY", json.dumps(digest(payload))).replace("PAYLOAD", encoded)
    Path(path).write_text(html, encoding="utf-8")
