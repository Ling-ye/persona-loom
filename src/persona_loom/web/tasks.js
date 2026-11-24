import {esc,option,empty,listen,btn,short,fmt,section} from "./common.js";

const approval={identify:"确认角色并采集",research:"确认证据并生成试样",pilot:"确认试样并生成完整数据",dataset:"确认数据集",
    prepare:"确认开训",train:"确认并登记模型",evaluate:"归档测评",package:"确认本地产物",publish:"确认发布"};
const pageTitle={dataset:"数据集构建",training:"后训练",evaluation:"测评"};
const metricNames={train:"训练",validation:"验证",test:"测评",fact:"事实",expression:"表达",reaction:"情境反应"};
function trainingDetails(row){
    const losses=row.losses||[];
    const history=losses.filter(v=>v.loss!=null||v.eval_loss!=null).slice(-30);
    let html="";
    if(row.measurements){
        const peak=row.measurements.peak_memory_reserved_bytes;
        html+=`<div class="facts"><span>训练方案 <b>${esc(row.method?.toUpperCase())}</b></span>
          <span>峰值显存 <b>${(peak/2**30).toFixed(2)} GiB</b></span>${row.best_eval_loss!=null?`<span>最佳验证损失 <b>${esc(row.best_eval_loss)}</b></span>`:""}</div>
          <details><summary>监督标签检查与原生 YAML</summary><pre>${esc(JSON.stringify(row.labels,null,2))}</pre><pre>${esc(row.yaml)}</pre></details>`;
    }
    if(history.length) html+=`<details open><summary>训练与验证损失</summary><table><thead><tr><th>步数</th><th>训练损失</th><th>验证损失</th></tr></thead><tbody>
        ${history.map(v=>`<tr><td>${esc(v.step??v.current_steps)}</td><td>${esc(v.loss??"—")}</td><td>${esc(v.eval_loss??"—")}</td></tr>`).join("")}</tbody></table></details>`;
    return html;
}
function researchDetails(row){
    const r=row.research;if(!r)return "";
    return `<div class="facts">${Object.entries(r.coverage||{}).map(([s,counts])=>`<span><b>${esc(metricNames[s]||s)}</b> ${Object.entries(counts).map(([k,n])=>`${esc(metricNames[k]||k)} ${esc(n)}`).join(" · ")}</span>`).join("")}</div>
       ${[...(r.gaps||[]),...(r.curriculum_gaps||[]).map(v=>v.needed_source||v.reason||""),...(r.conflicts||[]).map(c=>c.reason)].filter(Boolean).map(g=>`<p>${esc(g)}</p>`).join("")}`;
}
export async function taskList(ctx,node,preferred="",changed=()=>{}){
    let active=preferred, stamp="", clock, generation=0, latest, lastList="";
    const page=ctx.page;
    node.innerHTML=section(page==="dataset"?"构建记录":page==="training"?"训练记录":"测评任务")+
        '<label class="pl-field run-choice"><span>选择记录</span><select></select></label><div class="run-content"></div>';
    const select=node.querySelector("select"), content=node.querySelector(".run-content");
    const render=async (force=false)=>{
        const token=++generation;
        const all=await ctx.req("/runs");
        if(!ctx.alive()||token!==generation)return;
        const items=all.filter(r=>r.page===page);
        const listStamp=JSON.stringify(items.map(r=>[r.id,r.status,r.stage]));
        if(!force && listStamp===lastList && latest?.status!=="running")return;
        lastList=listStamp;
        if(!items.some(r=>r.id===active))active=(items.find(r=>["running","awaiting_approval"].includes(r.status))||items[0])?.id||"";
        const opts=items.map(r=>option(r.id,`${short(r.id)} · ${r.label}`,active)).join("");
        if(select.innerHTML!==opts)select.innerHTML=opts;
        select.parentElement.hidden=items.length<2;
        if(!active){content.innerHTML=empty("暂无记录。");return;}
        const row=await ctx.req("/runs/"+active);
        if(!ctx.alive()||token!==generation)return;
        const next=JSON.stringify([row.id,row.status,row.stage,row.error,row.fingerprint,row.losses?.length,row.progress]);
        if(next===stamp&&!force)return;
        if(stamp && latest?.id===row.id && latest.status!==row.status)await changed(row);
        stamp=next;latest=row;
        const canApprove=!row.automatic && row.status==="awaiting_approval" && row.ready!==false;
        const status=`<div class="run-head"><strong>${esc(row.label)}</strong><span class="status">${esc(row.state_label)}</span><code>${short(row.id)}</code></div>`;
        let details=researchDetails(row)+trainingDetails(row);
        if(row.stage==="dataset" && row.summary?.split_counts){
            const counts=row.summary.split_counts, audit=row.audit;
            details+=`<div class="facts"><span>训练对话 <b>${esc(counts.train)}</b></span><span>验证对话 <b>${esc(counts.validation)}</b></span>
                <span>受监督回答 <b>${esc(row.summary.supervised_replies)}</b></span></div>`;
            if(audit)details+=`<details><summary>能力覆盖与拒收记录</summary>${Object.entries(audit.coverage).map(([k,n])=>`<p>${esc(k)} · ${esc(n)} 段</p>`).join("")}
                ${audit.rejections.length?audit.rejections.map(r=>`<p><code>${esc(r.slot)}</code>　${r.reasons.map(esc).join(" · ")}</p>`).join(""):"<p>本次审核未记录拒收。</p>"}</details>`;
        }
        if(row.build_report && row.status==="failed")details+=`<details open><summary>构建报告</summary><pre>${esc(JSON.stringify(row.build_report,null,2))}</pre></details>`;
        if(row.pilot_html) details+=`<div class="pilot">${row.pilot_html}</div>`;
        if(row.stage==="dataset" && row.summary) details+=`<details><summary>数据集审核汇总</summary><pre>${esc(JSON.stringify(row.summary,null,2))}</pre></details>`;
        if(row.stage==="identify"&&row.identity?.candidates){
            details+=`<label class="pl-field">角色候选<select data-candidate>${row.identity.candidates.map((c,i)=>option(String(i),[c.name,c.world,c.description].filter(Boolean).join(" · "),String(row.identity.selected))).join("")}</select></label>`;
        }
        const actions=[
            canApprove?btn("approve",approval[row.stage]||"确认",true):"",
            row.stage==="research"&&row.ready===false?btn("retry","调整来源后重新采集"):"",
            ["pending","failed","interrupted","cancelled"].includes(row.status)?btn("resume","开始或恢复"): "",
            row.status==="running"?btn("cancel","取消任务"):"",
            row.status==="completed"&&row.stage==="dataset"&&row.dataset?btn("train","用于后训练"): "",
            row.status==="completed"&&row.stage==="train"&&row.version?btn("eval","去测评"): "",
            row.stage==="evaluate"&&["completed","awaiting_approval"].includes(row.status)?btn("report","查看本次结果"):"",
        ].join("");
        content.innerHTML=status+(row.error?`<p class="note-error">${esc(row.error)}</p>`:"")+
            (row.progress?`<p>${esc(row.progress)}</p>`:"")+details+`<div class="actions">${actions}</div>`;
        for(const b of content.querySelectorAll("[data-action]"))listen(ctx,b,"click",async()=>{
            const a=b.dataset.action;
            if(a==="retry")return node.dispatchEvent(new CustomEvent("retry-sources",{detail:row.source_ids,bubbles:true}));
            if(a==="train")return ctx.go("training",{dataset:row.dataset});
            if(a==="eval")return ctx.go("evaluation",{version:row.version});
            if(a==="report")return node.dispatchEvent(new CustomEvent("assessment",{detail:row.id,bubbles:true}));
            let finger=row.fingerprint;
            const candidate=content.querySelector("[data-candidate]");
            if(a==="approve" && candidate && Number(candidate.value)!==row.identity.selected){
                const selected=await ctx.req(`/runs/${row.id}/candidate`,"POST",{index:Number(candidate.value)});
                finger=selected.fingerprint;
            }
            const result=await ctx.req(`/runs/${row.id}/${a}`,"POST",a==="approve"?{fingerprint:finger}:{});
            if(!ctx.alive())return;
            if(result.page && result.page!==page)return ctx.go(result.page);
            await changed(result);await render(true);
        });
    };
    listen(ctx,select,"change",async()=>{active=select.value;await render(true);});
    await render(true);
    let checking=false;
    clock=setInterval(async()=>{
        if(checking||!ctx.alive()||document.hidden)return;
        checking=true;
        try{await render();}catch(e){if(ctx.alive())ctx.note(e.message,true);}finally{checking=false;}
    },4500);
    ctx.cleanups.push(()=>clearInterval(clock));
    return async ident=>{if(ident)active=ident;await render(true);};
}
