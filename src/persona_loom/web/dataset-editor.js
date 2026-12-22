import {btn, empty, esc, field, fmt, listen, option, section, select, short} from "./common.js";

export function datasetEditor(ctx, node, onVersions){
    let version="", versions=[], split="", offset=0, total=0, seq=0, listSeq=0;
    const limit=20;
    node.innerHTML=section("数据集版本")+`<div class="fields">${field("查看版本",select("version",[]))}
        ${field("样本分区",select("split",[["","全部"],["train","训练"],["validation","验证"]]))}</div>
        <div class="version-info"></div><div class="sample-page"></div>
        <div class="actions">${btn("prev","上一页")}<span class="range"></span>${btn("next","下一页")}</div>
        <div class="actions">${btn("save","保存为新版本",true)}<span class="draft-count"></span>${btn("train","用于后训练")}</div>`;
    const picker=node.querySelector("[name=version]"), page=node.querySelector(".sample-page");
    const act=name=>node.querySelector(`[data-action="${name}"]`);
    const key=()=>`persona-loom.draft.${ctx.role}.${version}`;
    let draft={edits:{},deletions:[]};
    function counts(){
        const edited=Object.keys(draft.edits).filter(id=>!draft.deletions.includes(id)).length;
        node.querySelector(".draft-count").textContent=`已修改 ${edited} 段 · 待删除 ${draft.deletions.length} 段`;
        act("save").disabled=!edited && !draft.deletions.length;
    }
    function saveDraft(){
        counts();
        if(Object.keys(draft.edits).length||draft.deletions.length)sessionStorage.setItem(key(),JSON.stringify(draft));
        else sessionStorage.removeItem(key());
    }
    function sample(item){
        const removed=draft.deletions.includes(item.id), texts=draft.edits[item.id]||item.messages.map(m=>m.content);
        const sealed=item.receipt.kind==="sealed_recording";
        const proof=sealed?"封存实录":item.receipt.kind==="human"?"人工修改":"AI 审核";
        const detail=sealed?{分组:item.receipt.part,审核理由:item.receipt.reason}:
            item.receipt.kind==="human"?{原版本:item.receipt.source_version}:item.receipt.audit||item.reviews;
        return `<details class="document" data-sample="${esc(item.id)}"><summary>${removed?"待删除 · ":""}${item.split==="train"?"训练":"验证"} · ${esc(texts[0])}</summary>
            <div class="turns">${texts.map((t,i)=>field(`${i%2?"回答":"提问"} · 第 ${1+Math.floor(i/2)} 轮`,
            `<textarea rows="3" data-turn="${i}" ${removed?"disabled":""}>${esc(t)}</textarea>`)).join("")}</div>
            <details><summary>证据与审核依据 · ${proof}</summary>${item.evidence.map(e=>`<blockquote>${esc(e.quote)}<p>${esc(e.url)} · ${esc(e.start)}–${esc(e.end)}</p></blockquote>`).join("")}
            <pre>${esc(JSON.stringify(detail,null,2))}</pre></details>
            ${btn("remove",removed?"撤销删除":"删除这段对话")}</details>`;
    }
    async function render(){
        const token=++seq, selected=versions.find(v=>v.id===version);
        const info=node.querySelector(".version-info");
        info.innerHTML=selected?`<p>${esc(fmt(selected.created))} · 训练 ${selected.counts.train} 段 · 验证 ${selected.counts.validation} 段${selected.parent?" · 父版 "+esc(short(selected.parent)):""}</p>`:"";
        const stats=selected?.changes;
        if(selected?.dataset_status==="official"&&stats?.core!=null&&stats?.scene!=null){
            info.innerHTML=`<p>${esc(selected.name)} · 核心 ${esc(stats.core)} 段，带背景 ${esc(stats.scene)} 段。
                共 ${esc(selected.counts.train)} 个训练目标，另有 ${esc(selected.counts.validation)} 条验证记录。</p>`;
        }else if(stats?.added){
            info.innerHTML+=`<p>${stats.status==="partial"?"部分完成":"构建完成"} · 新增训练 ${stats.added.train||0}，验证 ${stats.added.validation||0} · 尚缺训练 ${stats.missing.train}，验证 ${stats.missing.validation}</p>`;
            if(stats.rejected.length||stats.stopped)info.innerHTML+=`<details><summary>拒收和停止原因</summary><pre>${esc(JSON.stringify([stats.stopped,...stats.rejected].filter(Boolean),null,2))}</pre></details>`;
        }else if(stats)info.innerHTML+=`<p>本版修改 ${stats.edited} 段，删除 ${stats.deleted} 段</p>`;
        page.innerHTML=empty(selected?"正在读取样本…":"构建完成后可在这里逐条查看和编辑。");
        const official=versions.find(v=>v.dataset_status==="official");
        act("train").disabled=!selected||!!official&&official.id!==version;
        act("prev").disabled=true;act("next").disabled=true;
        node.querySelector(".range").textContent="";counts();
        if(!selected)return;
        const data=await ctx.req(`/datasets/${version}/samples?`+new URLSearchParams({split,offset,limit}));
        if(token!==seq||!ctx.alive())return;
        if(data.clip_style_available){
            info.insertAdjacentHTML("beforeend", `<div class="actions">${btn("clip-style","从直播原答生成风格样本")}<span class="clip-style-status" role="status"></span></div>`);
            listen(ctx,act("clip-style"),"click",async()=>{
                const button=act("clip-style"), id=version;
                if(button.dataset.child){await refresh(button.dataset.child);return;}
                button.disabled=true;
                try{await showStyleJob(id,token,await ctx.req(`/datasets/${id}/clip-style`,"POST",{}));}
                catch(e){button.disabled=false;throw e;}
            });
            showStyleJob(version,token).catch(e=>ctx.note(e.message,true));
        }
        total=data.total;
        page.innerHTML=data.items.map(sample).join("")||empty("此分区没有样本。");
        node.querySelector(".range").textContent=total?`${offset+1}–${offset+data.items.length} / ${total} 段`:"0 段";
        act("prev").disabled=offset===0;act("next").disabled=offset+limit>=total;
        for(const el of page.querySelectorAll("[data-sample]")){
            const item=data.items.find(r=>r.id===el.dataset.sample);
            const inputs=[...el.querySelectorAll("textarea")];
            for(const input of inputs)listen(ctx,input,"input",()=>{
                const texts=inputs.map(t=>t.value);
                if(texts.every((t,i)=>t===item.messages[i].content))delete draft.edits[item.id];
                else draft.edits[item.id]=texts;
                el.querySelector("summary").textContent=(item.split==="train"?"训练":"验证")+" · "+texts[0];
                saveDraft();
            });
            const remove=el.querySelector('[data-action="remove"]');
            listen(ctx,remove,"click",()=>{
                const deleted=!draft.deletions.includes(item.id);
                if(deleted)draft.deletions.push(item.id);else draft.deletions=draft.deletions.filter(id=>id!==item.id);
                inputs.forEach(input=>input.disabled=deleted);
                el.querySelector("summary").textContent=(deleted?"待删除 · ":"")+(item.split==="train"?"训练":"验证")+" · "+inputs[0].value;
                remove.textContent=deleted?"撤销删除":"删除这段对话";saveDraft();
            });
        }
    }
    async function showStyleJob(id,token,submitted){
        const status=submitted || await ctx.req(`/datasets/${id}/clip-style`);
        if(!ctx.alive() || version!==id || seq!==token)return;
        const line=node.querySelector(".clip-style-status"),button=node.querySelector('[data-action="clip-style"]');
        if(!line || !button)return;
        button.disabled=status.status==="running";
        const progress=status.cards ? `已审核 ${Number(status.reviewed)}/${Number(status.cards)} 种接话方式。` : "正在核验录音并提炼接话方式。";
        line.textContent=({idle:"",running:progress,interrupted:"任务已中断，可从已完成的调用继续。",
            failed:status.error,complete:`已收录 ${status.added || 0} 段；审核剔除 ${status.rejected || 0} 段。`})[status.status]||"";
        if(status.status==="running"){
            setTimeout(()=>{if(ctx.alive() && version===id && seq===token)showStyleJob(id,token).catch(e=>ctx.note(e.message,true));},4000);
        }else if(status.status==="complete" && status.dataset!==id){
            button.textContent="查看生成的子版本";button.dataset.child=status.dataset;
        }
    }
    function selectVersion(id){
        version=id;offset=0;picker.value=id;
        draft=JSON.parse(sessionStorage.getItem(key())||'{"edits":{},"deletions":[]}');
        return render();
    }
    async function refresh(preferred){
        const stamp=++listSeq, data=await ctx.req("/datasets");
        if(stamp!==listSeq||!ctx.alive())return;
        versions=data;onVersions(data);
        const id=preferred||version||data[0]?.id||"";
        picker.innerHTML=data.map(v=>option(v.id,`${v.name} · ${short(v.id)}`,id)).join("");
        if(id!==version||!id)await selectVersion(id);
    }
    listen(ctx,picker,"change",()=>selectVersion(picker.value));
    listen(ctx,node.querySelector("[name=split]"),"change",e=>{split=e.target.value;offset=0;return render();});
    listen(ctx,act("prev"),"click",()=>{offset=Math.max(0,offset-limit);return render();});
    listen(ctx,act("next"),"click",()=>{offset+=limit;return render();});
    listen(ctx,act("train"),"click",()=>ctx.go("training",{dataset:version}));
    listen(ctx,act("save"),"click",async()=>{
        node.inert=true;
        try{
            const edits=Object.fromEntries(Object.entries(draft.edits).filter(([id])=>!draft.deletions.includes(id)));
            const result=await ctx.req(`/datasets/${version}/revisions`,"POST",{edits,deletions:draft.deletions});
            sessionStorage.removeItem(key());
            if(ctx.alive()){
                if(result.id===version)await selectVersion(version);
                else await refresh(result.id);
                ctx.note("已保存数据集版本 "+short(result.id));
            }
        }finally{node.inert=false;}
    });
    return refresh;
}
