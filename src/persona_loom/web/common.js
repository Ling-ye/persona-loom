export const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
export const option = (id,label,selected) => `<option value="${esc(id)}"${id === selected ? " selected" : ""}>${esc(label)}</option>`;
export const options = (pairs, selected) => pairs.map(([id,text]) => option(id,text,selected)).join("");
export function field(label, control, help="") {
    const input = `<label class="pl-field"><span>${esc(label)}</span>${control}</label>`;
    if(!help)return input;
    const id = `field-note-${crypto.randomUUID()}`;
    return `<div class="field-with-help">${input}
        <button type="button" class="field-help-button" aria-label="${esc(label)}说明" popovertarget="${id}" aria-describedby="${id}">?</button>
        <span class="field-note" id="${id}" popover="auto" role="note">${esc(help)}</span></div>`;
}
export const select = (name,pairs,selected) => `<select name="${name}">${options(pairs,selected)}</select>`;
export const btn = (id,text,primary=false) => `<button type="button" data-action="${id}" class="${primary?"primary":"secondary"}">${esc(text)}</button>`;
export const tpl = (node,html) => { node.innerHTML=html; return node; };
export const short = id => id?.slice(0,8) || "—";
export const empty = message => `<p class="empty">${esc(message)}</p>`;
export const fmt = date => date ? new Date(date).toLocaleString("zh-CN",{hour12:false}) : "—";
export const nums = (name,label,initial,min,max,step=1,help="") => field(label,`<input type="number" name="${name}" value="${initial}" min="${min}" max="${max}" step="${step}">`,help);
export const uuid = () => crypto.randomUUID();

export async function api(path, method="GET", body) {
    const init={method,cache:"no-store",headers:{}};
    if(body instanceof FormData) init.body=body;
    else if(body!==undefined) {
        init.headers["Content-Type"]="application/json";
        init.body=JSON.stringify(body);
    }
    const response=await fetch("/api/v1"+path,init);
    const data=await response.json();
    if(!response.ok) throw Error(Array.isArray(data.detail) ? data.detail.map(x=>`${x.loc?.slice(1).join(".")} ${x.msg}`).join(" · ") : data.detail || "请求失败。");
    return data;
}

export function listen(ctx,el,event,fn){
    el.addEventListener(event,async e=>{
        const button=event==="click" && el.matches("button");
        if(button && el.getAttribute("aria-busy")==="true")return;
        if(button)el.setAttribute("aria-busy","true");
        try { await fn(e); }
        catch(error){if(ctx.alive()) ctx.note(error.message,true);}
        finally {if(button)el.removeAttribute("aria-busy");}
    });
}
export function teaching(config, search=false, help={}) {
    return `<div class="fields">${field("教师",select("teacher_backend",[["codex","Codex CLI"],["openai","OpenAI API"]],"codex"))}
        ${field("生成与审核模型",select("teacher_model",config.teachers.codex.map(v=>[v,v])),help.teacher_model)}
        ${search?field("检索模型",select("search_model",config.search_models.map(v=>[v,v])),help.search_model):""}</div>`;
}
export function bindTeacher(root,config) {
    const provider=root.querySelector("[name=teacher_backend]");
    provider.onchange=()=>{root.querySelector("[name=teacher_model]").innerHTML=options(config.teachers[provider.value].map(v=>[v,v]));};
}
export function values(root) {
    const result={};
    for(const el of root.querySelectorAll("input[name],select[name],textarea[name]")){
        if(el.disabled || !el.value.trim()) continue;
        result[el.name]=el.type==="number" ? Number(el.value) : el.value;
    }
    return result;
}
export function section(title, action="") {
    return `<header class="section-head"><h2>${esc(title)}</h2>${action}</header>`;
}
