import {esc,btn,empty,section,field,short,fmt,option,select,uuid,listen,teaching,bindTeacher,values} from "./common.js";
import {taskList} from "./tasks.js";

const labels={overall:"整体通过率",identity:"身份",factual_support:"事实支持",expression:"表达",relationship_boundary:"关系边界",
    memory:"记忆",responsiveness:"回应",general_correctness:"通用正确性",self_reference:"自称",markers_pass:"表达特征",
    style_pass:"风格",facts_pass:"事实",question_correct:"答题正确性"};
const splits={development:"开发集",heldout:"留出集",regression:"回归集",A:"A · 身份提示",B:"B · 完整角色提示"};
function chart(group,mode){
    const points=group.points,width=Math.max(440,points.length*90+90),height=175,left=42,right=width-42;
    const times=points.map(p=>Date.parse(p.at));
    const coords=new Map(points.map((p,i)=>{
        let fraction=points.length===1?.5:i/(points.length-1);
        if(mode==="time"&&times.at(-1)>times[0])fraction=(times[i]-times[0])/(times.at(-1)-times[0]);
        return [p.report,[left+(right-left)*fraction,130-p.rate*105]];
    }));
    const lines=group.edges.map(([a,b])=>{const [x,y]=coords.get(a),[xx,yy]=coords.get(b);return `<line x1="${x}" y1="${y}" x2="${xx}" y2="${yy}" stroke="#0e766c" stroke-width="2"/>`;}).join("");
    return `<div class="chart"><svg viewBox="0 0 ${width} ${height}" aria-label="测评通过率曲线" style="min-width:${width}px" role="group">
       ${[0,.5,1].map(n=>`<line x1="${left}" y1="${130-n*105}" x2="${right}" y2="${130-n*105}" stroke="#cbd6d4" stroke-dasharray="3 4"/><text x="4" y="${134-n*105}">${n*100}%</text>`).join("")}
       ${lines}${points.map((p,i)=>{const [x,y]=coords.get(p.report),caption=mode==="time"?new Date(p.at).toLocaleTimeString("zh-CN"):p.label;
            return `<g tabindex="0" role="button" data-report="${esc(p.report)}" aria-label="${esc(caption)}，通过 ${p.passed}/${p.total}，打开报告">
             <title>${esc(fmt(p.at))} · ${esc(p.label)} · ${p.passed}/${p.total}</title><circle cx="${x}" cy="${y}" r="13" fill="transparent"/>
             <circle cx="${x}" cy="${y}" r="5" fill="#0e766c"/><text x="${x}" y="157" text-anchor="middle">${esc(caption)}</text></g>`;}).join("")}</svg></div>`;
}
function reportHtml(data,selectedSplit){
    const items=Object.entries(data.parts||{});
    let html=`<div class="run-head"><strong>${esc(data.suite_name||"历史测评")}</strong><code>${short(data.version)}</code><span class="status">${esc(data.status)}</span></div>
        <p class="subtle">${esc(data.exposure||"")} ${esc(data.rubric||"")} · ${esc(fmt(data.completed_at||data.created))}</p>`;
    if(!items.length)return html+(data.partial_answers||[]).map(r=>`<details><summary>${esc(r.case_id)} · 第 ${esc(r.messages?r.turn+1:r.turn)} 轮</summary>
        <p><b>用户</b>　${esc(r.messages?.at(-1)?.content||r.history?.at(-1)?.content)}</p><p><b>模型</b>　${esc(r.text??r.response)}</p></details>`).join("")+
        (data.history?`<pre>${esc(JSON.stringify(data.history,null,2))}</pre>`:empty("这份记录没有完整的逐题评分。"));
    for(const [split,p] of items.sort(([a])=>a===selectedSplit?-1:1)){
        html+=`<h3>${esc(splits[split]||split)} · 通过 ${p.counts.overall} / ${p.total} 题</h3><div class="facts">${Object.entries(p.counts).filter(([k])=>k!=="overall").map(([k,n])=>`<span>${esc(labels[k]||k)} <b>${n}/${p.total}</b></span>`).join("")}</div>`;
        for(const c of [...p.cases].sort((a,b)=>Number(a.overall)-Number(b.overall))){
            const evidence=c.citations||[];
            html+=`<details><summary><span class="status ${c.overall?"":"bad"}">${c.overall?"通过":"未通过"}</span> ${esc(c.case_id)}</summary>
                ${(c.turns||[]).map(t=>`<p><b>用户</b>　${esc(t.messages?.at(-1)?.content||t.user||t.history?.at(-1)?.content)}</p><p><b>模型</b>　${esc(t.text??t.response)}</p>`).join("")}
                <h4>评分依据</h4>${(c.reasons||[]).map(r=>`<p>${esc(r)}</p>`).join("")}${(c.failure_quotes||[]).map(q=>`<blockquote>${esc(q)}</blockquote>`).join("")}
                ${evidence.length?`<details><summary>评分参考原文（${evidence.length}）</summary>${evidence.map(e=>{
                    const origin=/^https?:\/\//i.test(e.url||"")?`<a href="${esc(e.url)}" target="_blank" rel="noopener noreferrer">来源</a>`:esc(e.url);
                    return `<blockquote>${esc(e.quote)}<p class="subtle">${esc(e.speaker||"资料叙述")} · ${esc(e.start??e.offset)}–${esc(e.end)} · ${origin}</p></blockquote>`;
                }).join("")}</details>`:(c.judge_evidence_ids||[]).length?`<p class="subtle">历史证据编号 ${c.judge_evidence_ids.map(id=>esc(short(id))).join(" · ")}</p>`:""}</details>`;
        }
    }
    return html;
}
export async function evaluationPage(ctx){
    const [initial,ds]=await Promise.all([ctx.req("/eval-suites"),ctx.req("/datasets")]);
    if(!ctx.alive())return;
    let suites=initial,version=ctx.state.version||"",suiteId=ctx.state.suite||"",part="",refreshTasks,previewToken="",stamp=0,chatSeq=0,graphSeq=0,reportSeq=0;
    const root=ctx.root,models=ctx.models,byId=id=>models.versions.find(v=>v.id===id);
    if(!byId(version))version=(models.versions.find(v=>v.base===models.base&&v.available)||models.versions[0])?.id||"";
    if(!suites.some(s=>s.id===suiteId))suiteId=(suites.find(s=>s.kind==="standard")||suites[0])?.id||"";
    root.innerHTML=`<section class="card">${section("运行测评",btn("import","导入题集"))}<div class="fields">
       ${field("模型版本",'<select name="version"></select>')}${field("测评集名称及版本",'<select name="suite"></select>')}
       ${field("测评分区",'<select name="split"></select>')}</div>
       <div class="protocol facts"></div><details class="settings judge"><summary>评分配置</summary>${teaching(ctx.config)}</details>
       <div class="actions">${btn("run","开始测评",true)}</div>
       <div class="importer" hidden><h3>导入自定义测评集</h3><a href="/api/v1/roles/${encodeURIComponent(ctx.role)}/eval-suites/template" download>下载单轮、多轮 JSONL 模板</a>
       <div class="fields">${field("题集名称",'<input name="suiteName">')}${field("选择 JSONL 文件",'<input type="file" name="file" accept=".jsonl">')}
       ${field("评分证据（可选）",select("context",[["","无"],...ds.map(d=>[d.id,d.name])]))}</div><div class="actions">${btn("check","预览题目")}${btn("freeze","确认冻结")}</div><div class="import-preview"></div></div></section>
       <section class="card">${section("测评结果")}<label class="pl-field">评测记录<select name="assessment"></select></label><div class="result"></div></section>
       <section class="card">${section("变化曲线")}<div class="fields">${field("比较方式",select("mode",[["versions","同题集跨版本"],["time","同一版本历次测评"]]))}
       ${field("指标",'<select name="metric"></select>')}</div><div class="trend"></div></section>
       <section class="card tasks"></section>
       <details class="card chat"><summary>手动试聊</summary><div class="chat-status"></div><div class="actions">${btn("start-chat","启动试聊")}${btn("stop-chat","停止试聊")}</div>
       <div class="messages"></div><form class="composer"><input name="message" aria-label="试聊消息" placeholder="输入消息…" autocomplete="off"><button class="primary">发送</button>${btn("clear","清空")}</form></details>`;
    const el=n=>root.querySelector(`[name="${n}"]`),action=n=>root.querySelector(`[data-action="${n}"]`);
    const store=()=>suites.find(s=>s.id===suiteId);
    function picks(){
        el("version").innerHTML=models.bases.map(b=>{
            const vv=models.versions.filter(v=>v.base===b.id);
            return vv.length?`<optgroup label="${esc(b.label)}">${vv.map(v=>option(v.id,v.label,version)).join("")}</optgroup>`:"";
        }).join("")||option("","暂无模型版本","");
        el("suite").innerHTML=suites.map(s=>option(s.id,`${s.name} · ${short(s.id)}`,suiteId)).join("")||option("","暂无题集","");
        const s=store(),parts=Object.keys(s?.counts||{});
        part=parts.includes(part)?part:(parts.includes("heldout")?"heldout":parts[0]||"");
        el("split").innerHTML=parts.map(k=>option(k,splits[k]||k,part)).join("");
        const dims=s?.kind==="cross-topic"?["overall","self_reference","markers_pass","style_pass","facts_pass","question_correct"]:
            ["overall","identity","factual_support","expression","relationship_boundary","memory","responsiveness","general_correctness"];
        el("metric").innerHTML=dims.map(k=>option(k,labels[k],el("metric").value)).join("");
        root.querySelector(".protocol").innerHTML=s?`<span><b>${esc(s.counts[part])}</b> 题</span><span>${esc(s.rubric)}</span><span>${s.kind==="cross-topic"?"专项回归测评":"冻结题集 · 回归测评"}</span>`:empty("可先导入一个测评集。");
        action("run").disabled=!byId(version)?.available||!s||!part;
    }
    async function showReport(id){
        const seq=++reportSeq;
        const where=root.querySelector(".result");
        if(!id){where.innerHTML=empty("所选模型和题集还没有测评结果。");return;}
        const data=await ctx.req("/assessments/"+id);
        if(seq!==reportSeq||!ctx.alive())return;
        if(![...el("assessment").options].some(o=>o.value===id))el("assessment").add(new Option(`${short(data.version)} · ${short(id)} · 对照记录`,id));
        el("assessment").value=id;where.innerHTML=reportHtml(data,part);
    }
    async function records(){
        const token=++stamp, all=await ctx.req("/assessments");
        if(token!==stamp||!ctx.alive())return;
        const own=all.filter(r=>r.version===version);
        const scoped=own.filter(r=>r.suite_id===suiteId&&r.split===part);
        const history=own.filter(r=>!r.suite_id);
        const entries=rows=>rows.map(r=>option(r.id,`${short(r.id)} · ${r.status} · ${fmt(r.completed_at||r.created)}`)).join("");
        el("assessment").innerHTML=(scoped.length?entries(scoped):option("","所选题集暂无记录",""))+
            (history.length?`<optgroup label="历史结论 · 题集未关联">${entries(history)}</optgroup>`:"");
        await showReport(scoped[0]?.id || (history[0]?.status.includes("用户停止")?history[0].id:""));
    }
    async function trend(){
        const seq=++graphSeq,node=root.querySelector(".trend"),mode=el("mode").value;
        if(!version||!suiteId||!part){node.innerHTML=empty("请选择模型和题集。");return;}
        const series=await ctx.req("/assessment-series?"+new URLSearchParams({version,suite_id:suiteId,split:part,mode,metric:el("metric").value}));
        if(seq!==graphSeq||!ctx.alive())return;
        node.innerHTML=series.length?series.map(g=>`${series.length>1?`<p class="subtle">${esc(g.basis.judge?.model)} · ${esc(g.basis.template||g.basis.condition)} · 口径 ${short(g.group)}</p>`:""}${chart(g,mode)}`).join(""):empty("暂无相同口径的完整评分。");
        node.querySelectorAll("[data-report]").forEach(p=>{
            const show=async()=>{await showReport(p.dataset.report);root.querySelector(".result").scrollIntoView({block:"nearest"});};
            listen(ctx,p,"click",show);listen(ctx,p,"keydown",e=>{if(["Enter"," "].includes(e.key)){e.preventDefault();return show();}});
        });
    }
    let current={phase:"stopped"},sending=false;
    const chat=root.querySelector(".chat");
    async function chatStatus(){
        if(!chat.open)return;
        const seq=++chatSeq,selected=version;
        const result=await ctx.req("/preview?"+new URLSearchParams({version:selected}));
        if(seq!==chatSeq||selected!==version||!ctx.alive())return;
        current=result.status;
        const own=current.role===ctx.role&&current.version===version,live=["starting","ready","generating","stopping"].includes(current.phase);
        root.querySelector(".chat-status").textContent=({ready:"已就绪",starting:"加载中",generating:"正在生成",stopping:"卸载中",stopped:"已停止",failed:"失败"})[current.phase]+(current.version?" · "+short(current.version):"")+(current.message?" · "+current.message:"");
        action("start-chat").textContent=live&&!own?"切换并启动":"启动试聊";
        action("start-chat").disabled=!byId(version)?.available||(live&&(own||current.phase!=="ready"));
        action("stop-chat").disabled=!live;
        root.querySelector(".messages").innerHTML=result.messages.map(m=>`<p><b>${m.role==="user"?"你":"模型"}</b>　${esc(m.content)}</p>`).join("");
        root.querySelector(".composer button").disabled=sending||!own||current.phase!=="ready";
    }
    async function refresh(){
        await Promise.all([records(),trend(),chatStatus()]);
    }
    picks();bindTeacher(root.querySelector(".judge"),ctx.config);
    listen(ctx,el("version"),"change",async()=>{version=el("version").value;picks();await ctx.save({version,base:byId(version)?.base||""});await refresh();});
    listen(ctx,el("suite"),"change",async()=>{suiteId=el("suite").value;picks();await ctx.save({suite:suiteId});await refresh();});
    listen(ctx,el("split"),"change",async()=>{part=el("split").value;picks();await refresh();});
    listen(ctx,el("mode"),"change",trend);listen(ctx,el("metric"),"change",trend);
    listen(ctx,el("assessment"),"change",()=>showReport(el("assessment").value));
    listen(ctx,action("run"),"click",async()=>{
        const r=await ctx.req("/eval-runs","POST",{version_id:version,suite_id:suiteId,split:part,...values(root.querySelector(".judge")),request_id:uuid()});
        await refreshTasks(r.id);ctx.note(r.error||"测评已创建。",!!r.error);
    });
    const importer=root.querySelector(".importer");
    action("import").onclick=()=>{importer.hidden=!importer.hidden;};
    const freeze=action("freeze");freeze.disabled=true;
    importer.addEventListener("input",()=>{previewToken="";freeze.disabled=true;});
    async function submit(confirm){
        const file=el("file").files[0];
        if(!file||!el("suiteName").value.trim())throw Error("请选择 JSONL 文件并填写题集名称。");
        return ctx.req("/eval-suites/import","POST",{name:el("suiteName").value.trim(),jsonl:await file.text(),evidence_dataset:el("context").value,confirm});
    }
    listen(ctx,action("check"),"click",async()=>{
        const r=await submit("");
        root.querySelector(".import-preview").innerHTML=r.errors.map(e=>`<p class="note-error">第 ${e.line} 行 · ${esc(e.reason)}</p>`).join("")+
            Object.entries(r.preview).flatMap(([s,rows])=>rows.map(q=>`<details><summary>${esc(splits[s])} · ${esc(q.id)} · ${esc(q.users[0])}</summary><pre>${esc(q.users.join("\n"))}</pre><p>${esc(q.criteria)}</p></details>`)).join("");
        previewToken=r.errors.length?"":r.id;freeze.disabled=!previewToken;
    });
    listen(ctx,freeze,"click",async()=>{const r=await submit(previewToken);suites=await ctx.req("/eval-suites");suiteId=r.id;picks();
        await ctx.save({suite:suiteId});importer.hidden=true;await refresh();ctx.note("题集版本已冻结。");});
    root.addEventListener("assessment",e=>showReport(e.detail).catch(x=>ctx.note(x.message,true)));
    listen(ctx,chat,"toggle",chatStatus);
    for(const a of ["start","stop"])listen(ctx,action(a+"-chat"),"click",async()=>{
        await ctx.req("/preview/"+a,"POST",{version,previous:[current.role||"",current.version||""]});await chatStatus();
    });
    listen(ctx,action("clear"),"click",async()=>{await ctx.req("/preview/clear","POST",{version});await chatStatus();});
    listen(ctx,root.querySelector(".composer"),"submit",async e=>{e.preventDefault();if(sending||!el("message").value.trim())return;
        sending=true;const selected=version,text=el("message").value;try{await ctx.req("/preview/chat","POST",{version:selected,text});if(selected===version)el("message").value="";}
        finally{sending=false;await chatStatus();}});
    const timer=setInterval(()=>{if(ctx.alive()&&chat.open)chatStatus().catch(e=>ctx.note(e.message,true));},2500);
    ctx.cleanups.push(()=>clearInterval(timer));
    await refresh();refreshTasks=await taskList(ctx,root.querySelector(".tasks"),"",refresh);
}
