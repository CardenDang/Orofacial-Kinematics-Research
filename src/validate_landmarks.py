"""Local landmark review tool. Run from project root: python src/validate_landmarks.py"""
import csv
from functools import lru_cache
from decimal import Decimal, InvalidOperation
import json
import re
import threading
import webbrowser
import os
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / 'outputs/annotated_frames'
OUTPUT = ROOT / 'data/metadata/landmark_validation.csv'
FIELDS = ['recording_id','frame_index','timestamp_sec','mouth_configuration','landmark_count','lip_placement','chin_placement','reference_placement','validation_status','notes','processing_version']
LOCK = threading.Lock()
@lru_cache(maxsize=None)
def timestamps(recording):
    speaker = recording.split('/')[0]
    if not re.fullmatch(r'[\w-]+', speaker):
        raise ValueError('Invalid recording ID')
    base = OUTPUT.parent / speaker
    with (base / 'recording_metadata.csv').open(newline='', encoding='utf-8-sig') as f:
        matches = [r for r in csv.DictReader(f) if r['recording_id'] == recording]
    if len(matches) != 1:
        raise ValueError(f'Expected one Task 1 recording for {recording}')
    path = (base / matches[0]['timestamps_csv']).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError('Invalid timestamp path')
    result = {}
    with path.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            index = int(row['frame_index'])
            if index in result:
                raise ValueError(f'Duplicate frame {index} in {path.name}')
            result[index] = row['timestamp_sec'] or ''
    return result


def load_items():
    for p in sorted(IMAGES.rglob('frame_*_original.jpg')):
        match = re.fullmatch(r'frame_(\d+)_original\.jpg', p.name)
        if not match:
            continue
        index = int(match[1])
        stem = p.name.removesuffix('_original.jpg')
        folder = p.parent.relative_to(IMAGES).as_posix()
        source = p.parent / 'source.json'
        item = dict(recording_id=folder, frame_index=index, timestamp_sec='', error='',
                    paths=[p, p.with_name(stem+'_all_landmarks.jpg'), p.with_name(stem+'_selected_landmarks.jpg')])
        try:
            if source.exists():
                item['recording_id'] = json.loads(source.read_text(encoding='utf-8-sig'))['recording_id']
            value = timestamps(item['recording_id']).get(index)
            if not value or not Decimal(value).is_finite():
                raise ValueError(f'Missing or invalid timestamp for frame {index}')
            item['timestamp_sec'] = value
        except (OSError, ValueError, KeyError, InvalidOperation, csv.Error) as exc:
            item['error'] = f'Task 1 lookup failed for {folder}. Check source.json and timestamp CSV. {exc}'
        yield item


ITEMS = list(load_items())
BY_FRAME = {(i['recording_id'], str(i['frame_index'])): i for i in ITEMS}
if len(BY_FRAME) != len(ITEMS):
    raise ValueError('Multiple annotation folders contain the same recording and frame.')


def read_rows():
    if not OUTPUT.exists(): return {}
    with OUTPUT.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError('Existing CSV has incompatible columns; back it up before changing its schema.')
        if set(reader.fieldnames) != set(FIELDS):
            raise ValueError('Existing CSV has extra columns; refusing to overwrite them.')
        return {(r['recording_id'], str(int(r['frame_index']))):r for r in reader}

def save_row(row):
    with LOCK:
        rows = read_rows()
        rows[(row['recording_id'],row['frame_index'])] = row
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        tmp = OUTPUT.with_suffix('.csv.tmp')
        with tmp.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows.values())
        os.replace(tmp, OUTPUT)

HTML = r'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Landmark review</title><style>
*{box-sizing:border-box}body{font:15px system-ui;background:#f3f5f8;color:#17253b;margin:0}main{max-width:1450px;margin:auto;padding:24px}h1{margin:0;font-size:26px}header{display:flex;justify-content:space-between;align-items:center;gap:15px;flex-wrap:wrap}small,p{color:#52647a}section{background:white;border:1px solid #d9e0e8;border-radius:12px;padding:16px;margin:16px 0}.images{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0}img{width:100%;height:340px;object-fit:contain;background:#17253b;border-radius:6px;cursor:zoom-in}figcaption{font-weight:600;margin-bottom:8px}.fields{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px}label{display:block;font-weight:600}input,select,textarea,button{font:inherit;padding:9px;border:1px solid #aab8c9;border-radius:6px;background:white;color:inherit}input,select,textarea{width:100%;margin-top:5px}button{cursor:pointer}button.primary{background:#234b75;color:white;border:0}button:disabled{opacity:.4;cursor:default}.nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.nav select{width:auto;max-width:100%}#status{font-weight:600;white-space:pre-wrap}progress{width:220px}dialog{max-width:95vw;max-height:95vh;border:0;background:#17253b}dialog img{height:auto;max-height:82vh;width:auto;max-width:88vw} @media(max-width:800px){.images{grid-template-columns:1fr}img{height:280px}}
</style></head><body><main><header><div><h1>Speech landmark validation</h1><p>Local research review · one row per recording and frame</p></div><div><progress id="progress"></progress> <span id="count"></span></div></header><section class="nav"><button id="prev">← Previous</button><select id="recording"></select><select id="frame"></select><button id="next">Next →</button><button id="pending">Next unreviewed</button></section><section class="images" id="images"></section><section><form id="form"><div class="fields" id="fields"></div><label style="margin-top:14px">Notes<textarea name="notes" rows="3" placeholder="Describe drift, occlusion, overlap, or uncertainty"></textarea></label><p>Timestamps come from Task 1. Leave unknown landmark counts blank. Do not assume 478 from an image alone. Use your actual processing version.</p><div class="nav"><button class="primary" type="submit">Save assessment</button><button type="button" id="saveNext">Save & next →</button><span id="status" role="status"></span></div></form></section><p>CSV: data/metadata/landmark_validation.csv · Click an image to enlarge. Saved rows are updated, not appended again.</p></main><dialog id="zoom"><button onclick="this.parentElement.close()">Close</button><div><img id="large"></div></dialog><script>
const $=id=>document.getElementById(id);let items=[],rows={},idx=0,dirty=false,busy=false;const form=$('form');const key=i=>JSON.stringify([i.recording_id,String(i.frame_index)]);const fields=[['timestamp_sec','Task 1 timestamp (seconds)','text'],['mouth_configuration','Mouth configuration',['','Closed','Partially open','Widely open','Rounded','Stretched','Lip-to-teeth contact','Other','Uncertain']],['landmark_count','Observed landmark count','number'],['lip_placement','Lip placement',['','Pass','Fail','Uncertain']],['chin_placement','Chin placement',['','Pass','Fail','Uncertain']],['reference_placement','Reference placement',['','Pass','Fail','Uncertain']],['validation_status','Overall assessment',['','Pass','Fail','Uncertain']],['processing_version','Processing version','text']];
for(const [name,label,type] of fields){let l=document.createElement('label');l.textContent=label;let e=document.createElement(Array.isArray(type)?'select':'input');e.name=name;e.readOnly=name==='timestamp_sec';if(Array.isArray(type)){for(const v of type)e.add(new Option(v||'Not assessed',v));}else{e.type=type;if(type==='number')e.step=name==='landmark_count'?'1':'any';if(name==='landmark_count')e.min=0;}l.append(e);$('fields').append(l)}
function progress(){let n=items.filter(i=>rows[key(i)]?.validation_status).length;$('progress').max=items.length||1;$('progress').value=n;$('count').textContent=`${n}/${items.length} reviewed`;}
function render(){if(!items.length){$('status').textContent='No matching original frames found. Check the output directory and filenames.';return;}let i=items[idx];$('recording').value=i.recording_id;$('frame').replaceChildren();items.forEach((j,k)=>{if(j.recording_id===i.recording_id)$('frame').add(new Option(`Frame ${j.frame_index}${rows[key(j)]?.validation_status?' ✓':''}`,k))});$('frame').value=idx;$('images').replaceChildren();['Original','All landmarks','Selected landmarks'].forEach((label,k)=>{let f=document.createElement('figure'),c=document.createElement('figcaption');c.textContent=label;f.append(c);if(i.available[k]){let im=document.createElement('img');im.src=`/image?i=${idx}&k=${k}`;im.alt=label;im.onclick=()=>{$('large').src=im.src;$('zoom').showModal()};f.append(im)}else{f.append('Image missing — inspect detection logs.')} $('images').append(f)});let r=rows[key(i)]||{};for(const [name] of fields)form.elements[name].value=r[name]??'';form.elements.timestamp_sec.value=i.timestamp_sec;
form.querySelector('[type=submit]').disabled=$('saveNext').disabled=!!i.error;
form.elements.notes.value=r.notes??'';dirty=false;$('status').textContent=i.error||(r.validation_status?'Saved assessment loaded':'');$('prev').disabled=idx===0;$('next').disabled=idx===items.length-1;progress()}
function go(n){if(busy||n<0||n>=items.length)return;if(dirty&&!confirm('Discard unsaved changes?')){$('recording').value=items[idx].recording_id;$('frame').value=idx;return;}idx=n;render()}
async function save(next){if(busy||!items.length||items[idx].error||!form.reportValidity())return;let i=items[idx],r=Object.fromEntries(new FormData(form));r.recording_id=i.recording_id;r.frame_index=String(i.frame_index);busy=true;try{let res=await fetch('/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(r)});let data=await res.json();if(!res.ok)throw Error(data.error);rows[key(i)]=r;dirty=false;render();$('status').textContent='Saved to CSV';if(next&&idx<items.length-1){idx++;render();}}catch(e){$('status').textContent='Save failed: '+e.message;}finally{busy=false}}
form.oninput=()=>{dirty=true;$('status').textContent='Unsaved changes'};form.onsubmit=e=>{e.preventDefault();save(false)};$('saveNext').onclick=()=>save(true);$('prev').onclick=()=>go(idx-1);$('next').onclick=()=>go(idx+1);$('frame').onchange=e=>go(Number(e.target.value));$('recording').onchange=e=>go(items.findIndex(i=>i.recording_id===e.target.value));$('pending').onclick=()=>{let n=items.findIndex((i,k)=>k>idx&&!rows[key(i)]?.validation_status);if(n<0)n=items.findIndex(i=>!rows[key(i)]?.validation_status);if(n>=0)go(n);else $('status').textContent='All frames reviewed.'};window.onbeforeunload=e=>{if(dirty){e.preventDefault();e.returnValue=''}};
fetch('/data').then(async r=>{let d=await r.json();if(!r.ok)throw Error(d.error);items=d.items;rows=d.rows;for(const id of new Set(items.map(i=>i.recording_id)))$('recording').add(new Option(id,id));idx=Math.max(0,items.findIndex(i=>!rows[key(i)]?.validation_status));render()}).catch(e=>$('status').textContent=e.message);
</script></body></html>'''

class Handler(BaseHTTPRequestHandler):
    def send(self, data, mime='application/json', status=200):
        if not isinstance(data, bytes): data=json.dumps(data).encode()
        self.send_response(status); self.send_header('Content-Type',mime); self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        u=urlparse(self.path)
        try:
            if u.path=='/': self.send(HTML.encode(),'text/html; charset=utf-8')
            elif u.path=='/data':
                with LOCK: rows=read_rows()
                self.send({'items':[{'recording_id':i['recording_id'],'frame_index':i['frame_index'],'timestamp_sec':i['timestamp_sec'],'error':i['error'],'available':[p.is_file() for p in i['paths']]} for i in ITEMS], 'rows':{json.dumps(list(k),separators=(',',':'),ensure_ascii=False):v for k,v in rows.items()}})
            elif u.path=='/image':
                q=parse_qs(u.query); i=int(q['i'][0]); k=int(q['k'][0]);
                if not 0<=i<len(ITEMS) or not 0<=k<3: raise ValueError('Invalid image index')
                self.send(ITEMS[i]['paths'][k].read_bytes(),'image/jpeg')
            else: self.send({'error':'Not found'},status=404)
        except Exception as e: self.send({'error':str(e)},status=400)
    def do_POST(self):
        try:
            if self.path!='/save': raise ValueError('Invalid endpoint')
            if self.headers.get('Origin') != f'http://127.0.0.1:{self.server.server_port}': raise ValueError('Invalid origin')
            size=int(self.headers['Content-Length']);
            if size>100000: raise ValueError('Request too large')
            r=json.loads(self.rfile.read(size)); row={k:str(r.get(k,'')) for k in FIELDS}
            item = BY_FRAME.get((row['recording_id'], row['frame_index']))
            if not item:
                raise ValueError('Unknown recording/frame')
            if item['error']:
                raise ValueError(item['error'])
            row['timestamp_sec'] = item['timestamp_sec']
            for k in ['lip_placement','chin_placement','reference_placement','validation_status']:
                if row[k] not in ('','Pass','Fail','Uncertain'): raise ValueError('Invalid assessment')
            save_row(row); self.send({'saved':True})
        except Exception as e: self.send({'error':str(e)},status=400)

if __name__=='__main__':
    if not ITEMS: raise SystemExit(f'No frame_*_original.jpg files found in {IMAGES}. Run from your project root.')
    read_rows()
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    url=f'http://127.0.0.1:{server.server_port}'
    print(f'Found {len(ITEMS)} frames. Open {url}\nCSV: {OUTPUT}\nPress Ctrl+C to stop.')
    webbrowser.open(url)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
