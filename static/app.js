const $ = id => document.getElementById(id);
const draft = $('draft'), output = $('output');
let lastResult = '';
function updateCount() { const text = draft.value.trim(); $('count').textContent = `${text ? text.split(/\s+/).length : 0} words · ${draft.value.length.toLocaleString()} / 12,000 characters`; }
draft.addEventListener('input', updateCount);
$('dismiss').addEventListener('click', e => e.currentTarget.parentElement.remove());
$('clear').addEventListener('click', () => { draft.value = ''; updateCount(); draft.focus(); });
$('copy').addEventListener('click', async () => { try { await navigator.clipboard.writeText(lastResult); $('copy').textContent = 'Copied ✓'; setTimeout(() => $('copy').textContent = 'Copy ↗', 1800); } catch { $('message').textContent = 'Could not copy automatically. Select the text to copy it.'; } });
// Word-level LCS, capped to avoid blocking the browser on very large drafts.
function showDiff(original, refined) {
  const a = original.match(/\s+|[^\s]+/g) || [], b = refined.match(/\s+|[^\s]+/g) || [];
  const left = document.createDocumentFragment(), right = document.createDocumentFragment();
  const add = (parent, text, tag) => { if (!tag) parent.append(document.createTextNode(text)); else { const el = document.createElement(tag); el.textContent = text; parent.append(el); } };
  if (a.length * b.length > 1500000) { add(right, refined); output.replaceChildren(right); return; }
  const rows = Array.from({length:a.length+1}, () => new Uint16Array(b.length+1));
  for(let i=a.length-1;i>=0;i--) for(let j=b.length-1;j>=0;j--) rows[i][j] = a[i]===b[j] ? 1+rows[i+1][j+1] : Math.max(rows[i+1][j], rows[i][j+1]);
  let i=0,j=0; while(i<a.length || j<b.length) { if(i<a.length && j<b.length && a[i]===b[j]) { add(left,a[i++]); add(right,b[j++]); } else if(j<b.length && (i===a.length || rows[i][j+1]>=rows[i+1][j])) add(right,b[j++],'mark'); else add(left,a[i++],'del'); }
  output.replaceChildren(right);
  // Original remains editable. A separate accessible comparison is shown below.
  const comparison = document.createElement('div'); comparison.className='comparison';
  const label = document.createElement('strong'); label.textContent='Original changes (removed text highlighted):'; comparison.append(label, document.createElement('br'), left); $('details').append(comparison);
}
$('refine').addEventListener('click', async () => {
  $('message').textContent=''; $('details').hidden=true; $('details').replaceChildren();
  if(draft.value.trim().length<30){$('message').textContent='Please enter at least 30 characters of draft text.';return;}
  const btn=$('refine'); btn.disabled=true; btn.firstChild.textContent='Refining your draft… '; $('copy').disabled=true;
  try {
    const response=await fetch('/api/refine',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:draft.value,discipline:$('discipline').value,academic_style:$('academic-style').value,intensity:document.querySelector('input[name=intensity]:checked').value,terms:$('terms').value.split(',').map(x=>x.trim()).filter(Boolean)})});
    const data=await response.json(); if(!response.ok) throw new Error(typeof data.detail==='string'?data.detail:'Unable to process this draft.');
    lastResult=data.refined; $('details').hidden=false; showDiff(data.original,data.refined); $('copy').disabled=false;
    $('result-meta').textContent=`Similarity ${Math.round(data.similarity*100)}% · ${data.locked_count} protected spans`;
    const summary=document.createElement('p'); summary.textContent=data.warnings.join(' '); $('details').prepend(summary);
    if(data.references.length){const refs=document.createElement('p'); refs.textContent='Style references: '; data.references.forEach((ref,i)=>{if(i) refs.append(', '); const link=document.createElement('a'); if (/^https?:\/\//i.test(ref.url)) {link.href=ref.url; link.target='_blank'; link.rel='noopener noreferrer';} link.textContent=`${ref.title} (${ref.year})`; refs.append(link)}); $('details').append(refs)}
  } catch(e){$('message').textContent=e.message || 'Something went wrong. Please try again.';}
  finally{btn.disabled=false;btn.firstChild.textContent='Refine my draft ';}
});
fetch('/api/status').then(r=>r.json()).then(s=>{if(!s.editor_configured || !s.similarity_ready) { $('message').textContent='Setup needed: configure the editorial model and local similarity model before refining. See the README.'; $('refine').disabled=true; }}).catch(()=>{$('message').textContent='Interface preview only: the editing backend and models are not connected. Refinement is unavailable.'; $('refine').disabled=true;});
