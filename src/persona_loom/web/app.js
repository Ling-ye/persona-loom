import {api,esc,listen,btn,empty} from "./common.js";
import {datasetPage} from "./dataset.js";
import {trainingPage} from "./training.js";
import {evaluationPage} from "./evaluation.js";

const pages={dataset:["数据集构建",datasetPage],training:["后训练",trainingPage],evaluation:["测评",evaluationPage]};
let initialized=false;

async function start(host){
    const config=await api("/roles");
    let active="",page="",epoch=0,ctx=null,pendingSave=Promise.resolve();
    const remembered=new Map();
    host.innerHTML=`<header class="mast"><div class="brand"><i aria-hidden="true"></i>PersonaLoom</div><div class="rolebar" role="tablist" aria-label="角色"></div>${btn("add-role","＋ 新增角色")}</header>
        <div class="add-role" hidden><form><label>角色名称 <input required maxlength="160" name="role" autocomplete="off"></label><button class="primary">添加角色</button><button type="button" data-action="close-role">取消</button></form></div>
        <div class="workspace"><nav class="pagebar" role="tablist" aria-label="角色功能"></nav><p class="notice" role="status" hidden></p><div class="page-body"></div></div>`;
    const notice=host.querySelector(".notice");
    function note(message,bad=false){
        notice.hidden=!message; notice.classList.toggle("error",bad);notice.textContent=message;
    }
    function nav(){
        const roles=host.querySelector(".rolebar");
        roles.innerHTML=config.roles.map(r=>`<button role="tab" aria-selected="${r.id===active}" data-role="${esc(r.id)}">${esc(r.name)}${config.roles.filter(x=>x.name===r.name).length>1?" · "+esc(r.world):""}</button>`).join("");
        roles.querySelectorAll("button").forEach(b=>b.onclick=()=>open(b.dataset.role).catch(e=>note(e.message,true)));
        const sections=host.querySelector(".pagebar");
        sections.innerHTML=Object.entries(pages).map(([id,[title]])=>`<button role="tab" aria-selected="${id===page}" data-page="${id}">${title}</button>`).join("");
        sections.querySelectorAll("button").forEach(b=>b.onclick=()=>open(active,b.dataset.page).catch(e=>note(e.message,true)));
    }
    async function open(role,requested,overrides={}){
        const token=++epoch;
        if(ctx) ctx.cleanups.forEach(f=>f());
        ctx=null; active=role;page=requested||"";nav();note("");
        const region=host.querySelector(".page-body");
        const panel=document.createElement("section");panel.className="panel";panel.setAttribute("role","tabpanel");
        region.replaceChildren(panel);panel.innerHTML=empty("正在读取…");
        const path="/roles/"+encodeURIComponent(role);
        const models=await api(path+"/versions");
        if(token!==epoch) return;
        const state=Object.assign({},models.view,remembered.get(role),overrides);
        page=requested || (pages[state.page]?state.page:"dataset");state.page=page;
        remembered.set(role,state);nav();
        const current={root:panel,config,models,state,role,page,cleanups:[],note,alive:()=>token===epoch,
            req:(p,m,b)=>api(path+p,m,b), go:(p,v={})=>open(role,p,v),
            save:changes=>{
                Object.assign(state,changes);
                if(!current.alive()) return Promise.resolve();
                pendingSave=pendingSave.catch(()=>{}).then(()=>api(path+"/view","PATCH",changes));
                return pendingSave;
            }};
        ctx=current;
        await current.save({page,...overrides});
        if(!current.alive()) return;
        await pages[page][1](current);
    }
    const form=host.querySelector(".add-role");
    host.querySelector('[data-action="add-role"]').onclick=()=>{form.hidden=false;form.querySelector("input").focus();};
    host.querySelector('[data-action="close-role"]').onclick=()=>{form.hidden=true;};
    listen({alive:()=>true,note},form,"submit",async e=>{
        e.preventDefault();const input=form.querySelector("input");
        const profile=await api("/roles","POST",{name:input.value.trim()});
        if(!config.roles.some(r=>r.id===profile.id)) config.roles.push(profile);
        form.hidden=true;input.value="";await open(profile.id,"dataset");
    });
    host.addEventListener("keydown",e=>{
        const tab=e.target.closest('[role="tab"]');
        if(!tab || !["ArrowLeft","ArrowRight"].includes(e.key))return;
        const tabs=[...tab.parentElement.querySelectorAll('[role="tab"]')];
        const button=tabs[(tabs.indexOf(tab)+(e.key==="ArrowLeft"?tabs.length-1:1))%tabs.length];
        e.preventDefault();button.click();button.focus();
    });
    await open(config.roles.some(r=>r.id===config.active)?config.active:config.roles[0].id);
}

export function mount(){
    if(initialized)return;
    const app=document.querySelector("gradio-app");
    const host=(app?.shadowRoot||document).querySelector("#persona-workbench");
    if(!host){setTimeout(mount,80);return;}
    initialized=true;
    start(host).catch(e=>{host.innerHTML=empty(e.message);});
}
