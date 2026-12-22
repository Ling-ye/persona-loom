import {esc,option,btn,field,empty,section,short,nums,values,uuid,listen} from "./common.js";
import {taskList} from "./tasks.js";

export async function trainingPage(ctx){
    let models=ctx.models, ds=await ctx.req("/datasets"),preferred=ctx.state.dataset||"";
    if(!ctx.alive())return;
    const official=ds.find(d=>d.dataset_status==="official");
    const root=ctx.root;
    root.innerHTML=`<section class="card">${section("配置 SFT 训练")}<div class="fields">
        ${field("已审核数据集",'<select name="dataset_id"></select>')}${field("底座模型",'<select name="base"></select>')}
        ${field("训练起点",'<select name="start"><option value="base">从底座开始</option><option value="parent">从版本继续训练</option></select>')}</div>
        <div class="custom-base" hidden>${field("底座 HF ID 或本机路径",'<input name="base_path">')}</div>
        <div class="tree-panel" hidden><div class="section-head"><h3>版本树</h3><span class="parent-label"></span></div><div class="version-tree"></div></div>
        <details class="settings"><summary>训练参数</summary><div class="fields params">
        ${nums("learning_rate","学习率",0.00005,0.000000001,1,"any")}${nums("epochs","训练轮数",official?1:2,0.01,20,0.01)}
        ${nums("effective_batch","有效批量",8,1,1024)}${nums("lora_rank","LoRA rank",8,1,256)}${nums("lora_alpha","LoRA alpha",16,1,1024)}
        ${nums("cutoff_len","上下文上限",4096,256,262144)}
        ${field("Factory 模板（可选）",'<input name="template">')}</div></details>
        <div class="actions">${btn("preflight","开始预检",true)}<span class="readiness subtle"></span></div></section>
        <section class="card tasks"></section>`;
    const el=n=>root.querySelector(`[name="${n}"]`);
    const tree=root.querySelector(".version-tree"), ready=root.querySelector('[data-action="preflight"]');
    let base=ctx.state.base||models.base;
    if(!models.bases.some(b=>b.id===base))base=models.base;
    let parent=ctx.state.version||"", refreshTasks;
    function setDatasets(){
        const current=ds.find(d=>d.dataset_status==="official");
        if(current){ds=[current];preferred=current.id;}
        const chosen=ds.some(d=>d.id===preferred)?preferred:ds[0]?.id||"";
        el("dataset_id").innerHTML=ds.length?ds.map(d=>option(d.id,`${d.name} · ${short(d.id)}`,chosen)).join(""):option("","暂无已审核数据集","");
        preferred=chosen;
    }
    function config(){
        const own=models.versions.filter(v=>v.base===base);
        const inherited=el("start").value==="parent",custom=base==="other";
        const selected=own.find(v=>v.id===parent);
        root.querySelector(".custom-base").hidden=!custom;
        root.querySelector(".tree-panel").hidden=!inherited;
        const rank=el("lora_rank"),alpha=el("lora_alpha");
        rank.disabled=alpha.disabled=inherited;
        if(inherited&&selected){rank.value=selected.rank||8;alpha.value=selected.alpha||16;}
        root.querySelector(".parent-label").textContent=inherited&&selected?`父版本 ${selected.label}`:"";
        if(inherited){
            tree.innerHTML=models.trees[base]||empty("这个底座还没有已登记版本。");
            tree.querySelectorAll("[data-version]").forEach(b=>{
                b.setAttribute("aria-pressed",String(b.dataset.version===parent));
                listen(ctx,b,"click",async()=>{
                parent=b.dataset.version;
                const linked=own.find(v=>v.id===parent)?.dataset;
                if(ds.some(d=>d.id===linked)){preferred=linked;setDatasets();}
                await ctx.save({base,version:parent,dataset:preferred});config();
                });
            });
        }
        ready.disabled=!preferred||(inherited&&!selected?.available)||(custom&&!el("base_path").value.trim());
        root.querySelector(".readiness").textContent=!preferred?"先在数据集构建页确认一版数据。":
            inherited&&!selected?.available?(selected?.missing?.join("、")||"请选择可用的父版本。"):"";
    }
    function bases(){el("base").innerHTML=models.bases.map(b=>option(b.id,b.label,base)).join("")+option("other","其他 HF ID 或本机路径",base);}
    setDatasets();bases();config();
    el("start").onchange=()=>{if(el("start").value==="base"){el("lora_rank").value=8;el("lora_alpha").value=16;}config();};
    el("base_path").oninput=config;
    listen(ctx,el("base"),"change",async()=>{base=el("base").value;parent="";config();if(base!=="other")await ctx.save({base,version:""});});
    listen(ctx,el("dataset_id"),"change",async()=>{preferred=el("dataset_id").value;config();await ctx.save({dataset:preferred});});
    listen(ctx,ready,"click",async()=>{
        const record=await ctx.req("/training-runs","POST",{...values(root.querySelector(".params")),dataset_id:preferred,
            base:base==="other"?el("base_path").value.trim():base,parent_version:el("start").value==="parent"?parent:"",request_id:uuid()});
        await refreshTasks(record.id);ctx.note(record.error||"预检任务已创建。",!!record.error);
    });
    refreshTasks=await taskList(ctx,root.querySelector(".tasks"),"",async row=>{
        if(row?.status==="completed"){models=await ctx.req("/versions");ds=await ctx.req("/datasets");setDatasets();bases();config();}
    });
}
