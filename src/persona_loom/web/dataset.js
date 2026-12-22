import {esc,option,select,btn,field,empty,section,short,fmt,nums,values,uuid,teaching,bindTeacher,listen} from "./common.js";
import {taskList} from "./tasks.js";
import {datasetEditor} from "./dataset-editor.js";

const types={url:"网址",guidance:"AI 搜索指引",file:"本地文件",directory:"本地目录",pack:"角色资料包"};
const hints={url:"https://…",guidance:"例如：查找角色的官方自我介绍和采访原文",file:"本机文件路径，或从浏览器选择",directory:"Windows 或 WSL 目录路径"};
const TOKENS_PER_W=10_000;

function roleSetting(name,label,defaultValue,choices,custom,help){
    const defaultLabel=choices.find(([value])=>value===defaultValue)?.[1] || defaultValue;
    const options=[["",`${defaultLabel}（角色默认）`], ...choices.filter(([value])=>value!==defaultValue),
        ...custom.map(([type,caption])=>[type,`${caption}…`])];
    return `<div class="pl-field" data-role-setting>
        ${field(label,select(name,options),help)}
        ${custom.map(([type,caption,example])=>`<label class="pl-field" data-setting-mode="${type}" hidden>
            <span>${esc(caption)}</span><input type="${type}" placeholder="${esc(example)}" disabled required>
        </label>`).join("")}</div>`;
}

function buildOptions(config,profile){
    return `<section class="card dataset-options" aria-label="构建选项">${section("构建选项")}
        <p class="build-intro subtle">选好来源后点击「开始构建」。AI 会采集、审核并合并样本，完成后可逐条修改。</p>
        <div class="build-group"><h3>版本与来源</h3><div class="fields">
            ${field("合并到哪一版",select("parent_dataset_id",[["","从零构建"]]))}
            ${field("联网补充",select("search_policy",[["gaps","资料有缺口时自动检索"],["off","仅使用指定来源"]]))}
        </div></div>
        <div class="build-group"><h3>对话数量</h3><div class="fields">
            ${nums("pilot_count","后台首批对话数",12,1,100,1,"先生成并自动审核这一批对话，通过的计入新增训练数量。")}
            ${nums("train_count","新增训练对话数",200,1,100000)}
            ${nums("validation_count","新增验证对话数",40,1,20000,1,"单独留出多少段对话。后训练时用它们计算验证损失，选择检查点。")}
        </div></div>
        <div class="build-group"><h3>角色设定</h3><div class="fields">
            ${roleSetting("canon_cutoff","角色知道哪些事？",profile.canon_cutoff || "以确认的资料范围为准",
                [["以确认的资料范围为准","本次资料里提到的经历"],["截至角色初次登场或出道时","只到初次登场或出道时"]],
                [["date","指定截止日期",""],["text","指定章节或事件","例如：主线第 3 章结束，或首场演出结束"]],
                "决定角色从哪个时间点回答。例如选到第 3 章，后面的剧情就属于角色的未来。"+
                (profile.pack?"使用冻结角色资料包时，截止点需与资料包一致。":""))}
            ${roleSetting("interlocutor","角色在和谁聊天？",profile.interlocutor || "新认识的聊天对象",
                [["新认识的聊天对象","初次见面的人"],["熟悉的朋友","熟悉的朋友"],["一起做事的同伴","一起做事的同伴"],["听众或粉丝","听众或粉丝"]],
                [["text","自定义聊天对象","例如：一起排练的搭档"]],
                "这是用户在对话里的身份。选朋友时，角色可以用熟人之间的称呼和语气。"+
                (profile.pack?"角色资料包另有称呼规则。":""))}
        </div></div>
        <div class="build-group"><h3>模型选择</h3>${teaching(config,true,{
            teacher_model:"教师用这个模型生成角色对话，再单独发起一次审核。",
            search_model:"启用联网补充时，这个模型按资料缺口或搜索指引查找可读取的原文。"
        })}</div>
        <div class="build-group"><h3>采集与预算</h3><div class="fields">
            ${nums("search_rounds","检索轮数",2,1,10)}
            ${nums("max_pages","来源读取上限",40,1,500,1,"本次采集最多读取多少个网址或本地文件。目录里的文件逐个计数。")}
            ${nums("request_limit","模型调用上限",10000,1,1000000)}
            ${nums("token_limit_w","Token 上限（W）",2000,1/TOKENS_PER_W,100_000,1/TOKENS_PER_W,"1 W 等于 1 万 token。填写 2000，表示本次任务的输入和输出合计预算为 2000 万 token。")}
        </div></div>
    </section>`;
}

export function datasetRunOptions(panel){
    const budget=panel.querySelector("[name=token_limit_w]");
    if(!budget.reportValidity())return null;
    const {token_limit_w:limitW,...options}=values(panel);
    if(limitW!==undefined)options.token_limit=Math.round(limitW*TOKENS_PER_W);
    for(const detail of panel.querySelectorAll("[data-setting-mode]:not([hidden])")){
        const input=detail.querySelector("input");
        if(input.type==="text")input.value=input.value.trim();
        if(!input.reportValidity())return null;
        const name=detail.parentElement.querySelector("select").name;
        options[name]=input.type==="date" ? `截至 ${input.value}（含当日）` : input.value;
    }
    return options;
}

function bindOptionNotes(panel, cleanups){
    const listeners = new AbortController();
    function positionNote(){
        const note = panel.querySelector(".field-note:popover-open");
        if(!note)return;
        const anchor = note.previousElementSibling.getBoundingClientRect();
        const {width, height} = note.getBoundingClientRect();
        const viewport = document.documentElement;
        const left = anchor.left + (anchor.width - width) / 2;
        const above = anchor.top - height - 6;
        const top = above >= 8 ? above : anchor.bottom + 6;
        note.style.left = `${Math.max(8, Math.min(left, viewport.clientWidth - width - 8))}px`;
        note.style.top = `${Math.max(8, Math.min(top, viewport.clientHeight - height - 8))}px`;
    }
    panel.addEventListener("toggle", positionNote, {capture:true, signal:listeners.signal});
    window.addEventListener("resize", positionNote, {signal:listeners.signal});
    window.addEventListener("scroll", positionNote, {capture:true, passive:true, signal:listeners.signal});
    cleanups.push(()=>listeners.abort());
}

async function sourceDetails(ctx,target,id,exclude,edit,saveSelection){
    let seq=0;
    async function load(snapshot=""){
        const token=++seq;
        const data=await ctx.req(`/sources/${id}?`+new URLSearchParams({snapshot}));
        if(!ctx.alive()||token!==seq)return;
        target.innerHTML=`<p class="source-value">${esc(data.value)}</p><div class="actions">
            ${data.snapshots.length?field("采集快照",select("snapshot",data.snapshots.map(s=>[s.id,`${short(s.id)} · ${fmt(s.created)}`]),data.snapshot)):""}
            ${data.kind!=="pack"?btn("edit","修改来源"):""}</div>
            ${(data.links||[]).length?`<details><summary>检索找到的链接 (${data.links.length})</summary>${data.links.map(url=>`<p>${esc(url)}</p>`).join("")}</details>`:""}
            ${(data.failures||[]).map(f=>`<p class="note-error">${esc(f.location)} · ${esc(f.reason)}</p>`).join("")}
            ${(data.deferred||[]).map(v=>`<p>本次限额内未读取 · ${esc(v)}</p>`).join("")}
            ${data.documents.map(d=>`<details class="document" data-doc="${esc(d.id)}"><summary>${esc(d.title||d.url)}${d.duplicate_of_group?" · 重复原文":""}</summary><div></div></details>`).join("")}
            ${data.documents.length?"":empty(data.snapshot?"这个快照没有可用原文。":"勾选来源并采集后，这里会显示原文和引用位置。")}`;
        const picker=target.querySelector("[name=snapshot]");
        if(picker)listen(ctx,picker,"change",()=>load(picker.value));
        const change=target.querySelector('[data-action="edit"]');
        if(change)listen(ctx,change,"click",()=>edit(data));
        for(const el of target.querySelectorAll("[data-doc]")){
            listen(ctx,el,"toggle",async()=>{
                if(!el.open||el.dataset.loaded)return;
                el.dataset.loaded="1";
                try{
                    const doc=await ctx.req(`/sources/${id}?`+new URLSearchParams({snapshot:data.snapshot,document:el.dataset.doc}));
                    const meta=data.documents.find(d=>d.id===el.dataset.doc);
                    const loc=meta.input_location||meta.url;
                    el.querySelector("div").innerHTML=`<p class="subtle">${esc(meta.url)} · ${esc(short(meta.text_sha256))}</p>
                        ${meta.duplicate_of_group?`<p>重复原文归属组 <code>${esc(meta.duplicate_of_group)}</code></p>`:""}
                        <label class="check"><input type="checkbox" ${exclude.has(loc)?"checked":""}> 下次采集排除此原文</label>
                        ${(doc.citations||[]).map(c=>`<blockquote><b>${esc(c.speaker||"资料叙述")} · ${esc(c.start)}–${esc(c.end)}</b><br>${esc(c.quote)}</blockquote>`).join("")}
                        <details><summary>查看完整原文</summary><pre>${esc(doc.text)}</pre></details>`;
                    listen(ctx,el.querySelector("input"),"change",async e=>{
                        if(e.target.checked)exclude.add(loc);else exclude.delete(loc);
                        await saveSelection();
                    });
                }catch(e){delete el.dataset.loaded;throw e;}
            });
        }
    }
    await load();
}

export async function datasetPage(ctx){
    const root=ctx.root;
    const chosen=new Set(ctx.state.source_ids||[]), excluded=new Set(ctx.state.excluded_sources||[]);
    const saveSelection=()=>ctx.save({source_ids:[...chosen],excluded_sources:[...excluded]});
    let editId="", refreshTasks;
    const profile=ctx.config.roles.find(role=>role.id===ctx.role);
    root.innerHTML=`${buildOptions(ctx.config,profile)}
       <section class="card">${section("参考数据源",btn("add","＋ 添加数据源"))}
       <form class="source-form" hidden>${field("来源类型",select("kind",Object.entries(types).filter(([k])=>k!=="pack")))}
       ${field("链接、文字或路径",'<input name="value" autocomplete="off">')}
       <label class="pl-field upload" hidden><span>选择本地文件</span><input type="file" accept=".txt,.md,.pdf,.jsonl,.srt,.vtt,.json"></label>
       <div class="actions"><button class="primary" type="submit">保存来源</button>${btn("close","取消")}</div></form>
       <div class="source-list"></div>
       <div class="actions"><button type="button" class="primary" data-action="collect" disabled>开始构建</button><span class="selection subtle"></span></div></section>
       <section class="card datasets"></section><section class="card tasks"></section>`;
    const optionsPanel=root.querySelector(".dataset-options");
    for(const group of optionsPanel.querySelectorAll("[data-role-setting]")){
        const picker=group.querySelector("select");
        picker.addEventListener("change",()=>{
            for(const detail of group.querySelectorAll("[data-setting-mode]")){
                detail.hidden=detail.dataset.settingMode!==picker.value;
                detail.querySelector("input").disabled=detail.hidden;
            }
        });
    }
    bindOptionNotes(optionsPanel,ctx.cleanups);
    bindTeacher(optionsPanel,ctx.config);
    const form=root.querySelector(".source-form"),list=root.querySelector(".source-list"),kind=form.elements.kind;
    const input=form.elements.value, file=form.querySelector('[type="file"]');
    const collect=root.querySelector('[data-action="collect"]');
    function syncSelected(){
        collect.disabled=!chosen.size;root.querySelector(".selection").textContent=`已选 ${chosen.size} 条`;
    }
    function showForm(item=null){
        editId=item?.id||"";form.hidden=false;kind.value=item?.kind||"url";input.value=item?.value||"";
        file.value="";setType();input.focus();
    }
    function setType(){input.placeholder=hints[kind.value];file.parentElement.hidden=kind.value!=="file"||!!editId;file.value="";}
    kind.onchange=setType;
    root.querySelector('[data-action="add"]').onclick=()=>showForm();
    root.querySelector('[data-action="close"]').onclick=()=>{form.hidden=true;};
    async function sources(){
        const rows=await ctx.req("/sources");if(!ctx.alive())return;
        for(const k of chosen) if(!rows.some(r=>r.id===k))chosen.delete(k);
        list.innerHTML=rows.length?`<div class="list-caption">当前数据源 <span>${rows.length}</span></div>`+rows.map(r=>
            `<div class="source-row"><input type="checkbox" aria-label="选择 ${esc(r.name)}" data-id="${esc(r.id)}" ${chosen.has(r.id)?"checked":""}>
            <details data-id="${esc(r.id)}"><summary><span class="source-kind">${esc(types[r.kind])}</span><strong>${esc(r.name)}</strong><span class="source-stat">${esc(r.status)} · ${r.evidence} 条证据</span></summary>
            <div class="source-detail"></div></details></div>`).join(""):empty("还没有参考数据源。");
        for(const check of list.querySelectorAll(".source-row > input"))listen(ctx,check,"change",async()=>{
            if(check.checked)chosen.add(check.dataset.id);else chosen.delete(check.dataset.id);
            syncSelected();await saveSelection();
        });
        for(const el of list.querySelectorAll(".source-row > details"))listen(ctx,el,"toggle",async()=>{
            if(!el.open||el.dataset.loaded)return;
            el.dataset.loaded="1";
            try{await sourceDetails(ctx,el.querySelector(".source-detail"),el.dataset.id,excluded,showForm,saveSelection);}
            catch(e){delete el.dataset.loaded;throw e;}
        });
        syncSelected();
    }
    const parent=optionsPanel.querySelector("[name=parent_dataset_id]");
    let parentChosen=false;
    parent.onchange=()=>{parentChosen=true;};
    const datasets=datasetEditor(ctx,root.querySelector(".datasets"),items=>{
        const official=items.find(v=>v.dataset_status==="official");
        const selected=parentChosen&&parent.value?parent.value:official?.id||(parentChosen?"":items[0]?.id||"");
        parent.innerHTML=(official?"":option("","从零构建",selected))+
            items.map(v=>option(v.id,v.name+" · "+short(v.id),selected)).join("");
    });
    listen(ctx,form,"submit",async e=>{
        e.preventDefault();const submit=form.querySelector('[type="submit"]');if(submit.disabled)return;submit.disabled=true;
        try{
            let saved;
            if(kind.value==="file" && file.files.length && !editId){
                const data=new FormData();data.append("file",file.files[0]);saved=await ctx.req("/sources/upload","POST",data);
            }else{
                if(!input.value.trim())throw Error("请输入来源或选择文件。");
                saved=await ctx.req(editId?"/sources/"+editId:"/sources",editId?"PUT":"POST",{kind:kind.value,value:input.value.trim()});
            }
            if(editId)chosen.delete(editId);
            chosen.add(saved.id);form.hidden=true;await saveSelection();await sources();ctx.note("来源已保存。");
        }finally{submit.disabled=false;}
    });
    root.addEventListener("retry-sources",async e=>{
        for(const id of e.detail)chosen.add(id);
        await sources();await saveSelection();list.scrollIntoView({block:"center"});ctx.note("已选中上次来源。调整勾选后点击「开始构建」。");
    });
    let lastRequest=null;
    listen(ctx,collect,"click",async()=>{
        const options=datasetRunOptions(optionsPanel);
        if(!options)return;
        const payload={...options,build_mode:"auto",parent_dataset_id:parent.value,source_ids:[...chosen],excluded_sources:[...excluded]};
        const signature=JSON.stringify(payload);
        if(lastRequest?.signature!==signature)lastRequest={signature,id:uuid()};
        const record=await ctx.req("/dataset-runs","POST",{...payload,request_id:lastRequest.id});
        lastRequest=null;
        if(ctx.alive()){await refreshTasks(record.id);ctx.note(record.error||"已开始自动构建。",!!record.error);}
    });
    await Promise.all([sources(),datasets()]);
    refreshTasks=await taskList(ctx,root.querySelector(".tasks"),"",async row=>{
        const completed=row?.automatic && row.status==="completed" && row.dataset;
        await Promise.all([sources(),datasets(completed || undefined)]);
        if(completed && ctx.alive())root.querySelector(".datasets").scrollIntoView({block:"start"});
    });
}
