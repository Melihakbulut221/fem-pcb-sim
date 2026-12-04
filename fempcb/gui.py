"""Browser interface: ``fempcb gui`` starts a server on this machine only
and opens the page.  Nothing leaves the computer."""
from __future__ import annotations

import base64
import json
import os
import tempfile
import threading
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__

_PAGE = r"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>fempcb</title><style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1c2430;--mute:#5f6b7a;--line:#dfe3e8;--acc:#1f6feb;--bad:#c62828;--ok:#1a7f4b}
@media (prefers-color-scheme:dark){:root{--bg:#14181d;--card:#1c2229;--ink:#e6eaef;--mute:#9aa6b2;--line:#2c343d;--acc:#58a6ff}}
*{box-sizing:border-box}html,body{height:100%}body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;display:flex;flex-direction:column}
header{padding:10px 16px;border-bottom:1px solid var(--line);display:flex;gap:14px;align-items:center;background:var(--card)}
header b{font-size:16px}header span{color:var(--mute)}
#wrap{flex:1;display:flex;min-height:0}
#left{width:440px;min-width:320px;padding:14px;overflow:auto;border-right:1px solid var(--line)}
#right{flex:1;display:flex;flex-direction:column;min-width:0}
iframe{flex:1;border:0;background:var(--bg)}
h3{margin:14px 0 6px;font-size:13px;text-transform:uppercase;letter-spacing:.04em;color:var(--mute)}
input[type=text],textarea,select{width:100%;padding:7px 9px;border:1px solid var(--line);border-radius:7px;
background:var(--card);color:var(--ink);font:inherit}
textarea{font:12.5px/1.4 ui-monospace,Menlo,Consolas,monospace;height:340px;resize:vertical;white-space:pre}
button{padding:7px 14px;border-radius:7px;border:1px solid var(--line);background:var(--card);color:var(--ink);
font:inherit;cursor:pointer}button.go{background:var(--acc);border-color:var(--acc);color:#fff;font-weight:600}
button:disabled{opacity:.5;cursor:default}.row{display:flex;gap:8px;margin:6px 0}.row>*{flex:1}
.mute{color:var(--mute);font-size:12.5px}#status{margin:8px 0;min-height:20px}
.err{color:var(--bad);white-space:pre-wrap}#info{white-space:pre-wrap;font:12px/1.4 ui-monospace,Menlo,monospace;
background:var(--card);border:1px solid var(--line);border-radius:7px;padding:8px;max-height:190px;overflow:auto}
#drop{border:2px dashed var(--line);border-radius:10px;padding:16px;text-align:center;color:var(--mute)}
#drop.over{border-color:var(--acc)}details{margin:8px 0}summary{cursor:pointer;color:var(--mute)}
.chips{display:flex;flex-wrap:wrap;gap:4px;max-height:110px;overflow:auto}
.chips span{border:1px solid var(--line);border-radius:10px;padding:0 7px;font-size:12px;cursor:pointer}
#welcome{padding:40px;max-width:720px;color:var(--mute)}#welcome h2{color:var(--ink)}
</style></head><body>
<header><b>fempcb</b><span>finite-element PCB checks · v__VERSION__ · runs on this computer only</span></header>
<div id=wrap><div id=left>
<h3>1 · Board</h3>
<div id=drop>Drop a board file here<br><span class=mute>.kicad_pcb · .PcbDoc · ODB++ .zip/.tgz · Gerber X2 .zip · IPC-2581 .xml · .hyp</span><br>
<input type=file id=file style="margin-top:8px"></div>
<div class=row><input type=text id=path placeholder="or a path on this computer"><button id=openb style="flex:0">Open</button></div>
<div id=info hidden></div>
<details id=helpers hidden><summary>Nets and parts (click to copy)</summary>
<div class=mute>power rail candidates</div><div class=chips id=rails></div>
<div class=mute>nets</div><div class=chips id=nets></div>
<div class=mute>parts</div><div class=chips id=parts></div></details>
<img id=pic hidden style="width:100%;border-radius:7px;margin-top:8px;background:#fff">
<h3>2 · Project</h3>
<div class=mute>Rails with their sources and loads, component powers, impedance targets. Starts with guesses
taken from the board: put in your real voltages, currents and powers.</div>
<div class=row><select id=addnet disabled><option value="">add a rail…</option></select>
<select id=addpart disabled><option value="">add a heat source…</option></select>
<select id=addz disabled><option value="">add an impedance target…</option></select>
<select id=addx disabled><option value="">add a check…</option><option value=ret>ground return of every rail</option>
<option value=xt>crosstalk between neighbouring tracks</option><option value=rv>return vias where signals change layer</option><option value=cl>clearance of a high-voltage net (IPC-2221B)</option><option value=tm>delay matching of a group of nets</option><option value=warm>warm-up after power-on</option></select></div>
<textarea id=proj spellcheck=false placeholder="open a board first"></textarea>
<div class=row><button class=go id=run disabled>Run checks</button><button id=save disabled>Save project</button>
<button id=dl disabled>Save report</button></div>
<div id=status class=mute></div>
</div><div id=right><div id=welcome><h2>Check a board in three steps</h2>
<p>1. Open a KiCad, Altium, ODB++, IPC-2581, Gerber X2 (zip) or HyperLynx board.<br>2. Edit the project on the left: which pads feed each
rail and which draw from it, how much the parts dissipate, which nets have an impedance target.<br>
3. Run. The report shows voltage drop, current density and via current against limits, the board temperature,
track impedance with reference-plane gaps, crosstalk between neighbouring tracks, and plane impedance.</p>
<p>No board at hand? <button id=demo>Open the demo board</button></p></div>
<iframe id=rep hidden></iframe></div></div>
<script>
const $=id=>document.getElementById(id);let board=null,html=null;
const st=(t,err)=>{$('status').textContent=t;$('status').className=err?'err':'mute'};
async function api(p,opt){const r=await fetch(p,opt);const j=await r.json();if(j.error)throw new Error(j.error);return j}
function chips(el,items){el.innerHTML='';items.forEach(n=>{const s=document.createElement('span');s.textContent=n;
 s.onclick=()=>{navigator.clipboard&&navigator.clipboard.writeText(n);st('copied '+n)};el.appendChild(s)})}
function opened(j){board=j.board;$('info').hidden=false;$('info').textContent=j.summary;$('helpers').hidden=false;
 chips($('rails'),j.rails);chips($('nets'),j.nets);chips($('parts'),j.parts);
 $('proj').value=JSON.stringify(j.project,null,2);$('run').disabled=false;$('save').disabled=false;st('board loaded');
 fill($('addnet'),'add a rail…',j.rails.concat(j.nets.filter(n=>!j.rails.includes(n))));
 fill($('addpart'),'add a heat source…',j.parts);$('addx').disabled=false;fill($('addz'),'add an impedance target…',j.routed);
 $('pic').hidden=false;$('pic').src='/api/layers.png?t='+Date.now()+'&board='+encodeURIComponent(board)}
function fill(sel,label,items){sel.innerHTML='';[label].concat(items).forEach((n,i)=>{const o=document.createElement('option');
 o.value=i?n:'';o.textContent=n;sel.appendChild(o)});sel.disabled=false}
function edit(fn){let pj;try{pj=JSON.parse($('proj').value)}catch(e){return st('project is not valid JSON: '+e.message,1)}
 fn(pj);$('proj').value=JSON.stringify(pj,null,2)}
$('addnet').onchange=async e=>{const net=e.target.value;e.target.value='';if(!net)return;
 try{const r=await api('/api/guess',{method:'POST',body:JSON.stringify({board:board,net:net})});
  edit(pj=>{pj.rails=(pj.rails||[]).filter(x=>x.net!=net);pj.rails.push(r.rail)});st('rail '+net+' added: check its source, loads and currents')}
 catch(err){st(err.message,1)}};
$('addpart').onchange=e=>{const ref=e.target.value;e.target.value='';if(!ref)return;
 const w=parseFloat(prompt('Power dissipated in '+ref+' (W)','0.5'));if(!(w>0))return;
 edit(pj=>{pj.thermal=pj.thermal||{ambient_c:25,h_top:10,h_bot:10,emissivity:0.9,components:[]};
  pj.thermal.components=(pj.thermal.components||[]).filter(x=>x.ref!=ref);pj.thermal.components.push({ref:ref,power_w:w})});st(ref+' added')};
$('addz').onchange=e=>{const net=e.target.value;e.target.value='';if(!net)return;
 const z=parseFloat(prompt('Target for '+net+' in ohm (single-ended; for a pair give the differential value and name both nets later)','50'));if(!(z>0))return;
 const pair=/(_P|_N|\+|-|DP|DM|DN)$/i.test(net);
 edit(pj=>{pj.impedance=pj.impedance||{targets:[]};pj.impedance.targets=pj.impedance.targets||[];
  pj.impedance.targets.push(pair?{nets:net,zdiff:z,tolerance_percent:10}:{nets:net,z0:z,tolerance_percent:10})});st('target for '+net+' added')};
$('addx').onchange=e=>{const k=e.target.value;e.target.value='';if(!k)return;
 if(k=='ret')edit(pj=>{(pj.rails||[]).forEach(r=>{r['return']=true})});
 if(k=='xt'){const t=parseFloat(prompt('Rise time of the signals (ps)','500'));if(!(t>0))return;
  edit(pj=>{pj.crosstalk={rise_time_ps:t,max_percent:5}})}
 if(k=='rv'){const n=prompt('Signal nets to look at (names or patterns, comma separated)','*');if(!n)return;
  edit(pj=>{pj.return_vias={nets:n.split(',').map(q=>q.trim()),max_distance_mm:3}})}
 if(k=='cl'){const n=prompt('High-voltage net (name or pattern)','VBUS');if(!n)return;
  const v=parseFloat(prompt('Its peak voltage against the rest of the board (V)','400'));if(!(v>0))return;
  edit(pj=>{pj.clearance=pj.clearance||{voltages:{},others_v:0,outer:'coated'};pj.clearance.voltages[n]=v})}
 if(k=='tm'){const n=prompt('Nets that must arrive together (names or patterns, comma separated)','DDR_DQ*');if(!n)return;
  const t=parseFloat(prompt('Allowed spread (ps)','10'));if(!(t>0))return;
  edit(pj=>{pj.timing=pj.timing||[];pj.timing.push({name:n,nets:n.split(',').map(q=>q.trim()),max_skew_ps:t})})}
 if(k=='warm'){const t=parseFloat(prompt('How long after power-on (s)','600'));if(!(t>0))return;
  edit(pj=>{pj.thermal=pj.thermal||{ambient_c:25,h_top:10,h_bot:10,emissivity:0.9,components:[]};pj.thermal.transient_s=t})}
 st('added: see the project text')};
async function openPath(p){st('reading…');try{opened(await api('/api/open',{method:'POST',body:JSON.stringify({path:p})}))}catch(e){st(e.message,1)}}
async function upload(f){st('reading '+f.name+'…');try{const b=await f.arrayBuffer();
 opened(await api('/api/upload?name='+encodeURIComponent(f.name),{method:'POST',body:b}))}catch(e){st(e.message,1)}}
$('openb').onclick=()=>openPath($('path').value.trim());$('file').onchange=e=>e.target.files[0]&&upload(e.target.files[0]);
$('demo').onclick=()=>openPath('__demo__');
const d=$('drop');d.ondragover=e=>{e.preventDefault();d.className='over'};d.ondragleave=()=>d.className='';
d.ondrop=e=>{e.preventDefault();d.className='';e.dataTransfer.files[0]&&upload(e.dataTransfer.files[0])};
$('run').onclick=async()=>{let pj;try{pj=JSON.parse($('proj').value)}catch(e){return st('project is not valid JSON: '+e.message,1)}
 $('run').disabled=true;st('starting…');
 try{await api('/api/run',{method:'POST',body:JSON.stringify({board:board,project:pj})});
  for(;;){await new Promise(r=>setTimeout(r,700));const s=await api('/api/status');
   if(s.state=='running'){st('… '+s.message);continue}
   if(s.state=='error'){st(s.message,1);break}
   html=s.html;$('welcome').hidden=true;$('rep').hidden=false;$('rep').srcdoc=html;$('dl').disabled=false;
   st((s.passed?'PASS':'FAIL')+' · '+s.checks+' checks, '+s.failed+' failed · '+s.seconds+' s');break}}
 catch(e){st(e.message,1)}$('run').disabled=false};
function save(name,text,type){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type}));
 a.download=name;a.click()}
$('save').onclick=()=>save('project.fempcb.json',$('proj').value,'application/json');
$('dl').onclick=()=>html&&save('fempcb_report.html',html,'text/html');
if('__START__')openPath('__START__');
</script></body></html>"""


_MAX_BODY = 256 * 1024 * 1024


class _State:
    def __init__(self):
        self.lock = threading.Lock()
        self.status = {"state": "idle"}
        self.layouts = {}
        self.tmp = tempfile.mkdtemp(prefix="fempcb_")


def _demo_path():
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (os.path.join(here, "data", "demo_board.hyp"),
                 os.path.join(here, "..", "examples", "demo", "demo_board.hyp")):
        if os.path.exists(cand):
            return os.path.abspath(cand)
    raise FileNotFoundError("the demo board is not installed")


def _open(state, path):
    from .layout import read_layout
    from .project import power_net_candidates, starter_project
    demo = path == "__demo__"
    if demo:
        path = _demo_path()
    path = os.path.abspath(os.path.expanduser(path))
    proj = None
    if path.lower().endswith(".json"):                 # a project file: open its board
        with open(path) as fh:
            proj = json.load(fh)
        board = proj["board"] if os.path.isabs(proj["board"]) else os.path.join(os.path.dirname(path), proj["board"])
        path = os.path.abspath(board)
    lay = read_layout(path)
    state.layouts[path] = lay
    if proj is None:
        demo_proj = os.path.join(os.path.dirname(path), "demo.fempcb.json")
        if demo and os.path.exists(demo_proj):
            with open(demo_proj) as fh:
                proj = json.load(fh)
        else:
            proj = starter_project(path, lay)
    proj["board"] = os.path.basename(path)
    return {"board": path, "summary": lay.summary() + "".join(f"\nwarning: {w}" for w in lay.warnings),
            "rails": power_net_candidates(lay, 12), "nets": lay.nets[:400],
            "routed": sorted({t.net for t in lay.tracks if t.net})[:400],
            "parts": sorted(lay.components)[:400], "project": proj}


def _run(state, board, proj):
    import time

    from .project import run_project
    from .report import html_report
    t0 = time.time()

    def say(msg):
        with state.lock:
            state.status = {"state": "running", "message": msg}
    try:
        proj = dict(proj)
        proj["board"] = board
        res = run_project(proj, layout=state.layouts.get(board), progress=say)
        say("drawing the report")
        page = html_report(res)
        with state.lock:
            state.status = {"state": "done", "html": page, "passed": res.passed, "checks": len(res.checks),
                            "failed": len(res.failed), "seconds": round(time.time() - t0, 1)}
    except Exception as exc:
        traceback.print_exc()
        msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
        with state.lock:
            state.status = {"state": "error", "message": f"{type(exc).__name__}: {msg}"}


def _handler(state, start):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body, ctype="application/json", code=200):
            data = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _local(self):
            host = (self.headers.get("Host") or "").split(":")[0]
            if host not in ("127.0.0.1", "localhost", "[::1]"):
                return False
            origin = self.headers.get("Origin")              # a page of another site must not drive this
            if origin and origin != "null":
                oh = urllib.parse.urlparse(origin).hostname or ""
                return oh in ("127.0.0.1", "localhost", "::1")
            return origin != "null"

        def do_GET(self):
            if not self._local():
                return self._send("{}", code=403)
            url = urllib.parse.urlparse(self.path)
            if url.path == "/":
                page = _PAGE.replace("__VERSION__", __version__).replace(
                    "__START__", json.dumps(start or "")[1:-1].replace("'", "\\'").replace("</", "<\\/"))
                return self._send(page, "text/html; charset=utf-8")
            if url.path == "/api/layers.png":
                board = urllib.parse.parse_qs(url.query).get("board", [""])[0]
                lay = state.layouts.get(board)
                if lay is None:
                    return self._send("{}", code=404)
                try:
                    from . import viz
                    return self._send(viz.fig_layers(lay), "image/png")
                except Exception:
                    return self._send("{}", code=404)
            if url.path == "/api/status":
                with state.lock:
                    return self._send(json.dumps(state.status))
            self._send("{}", code=404)

        def do_POST(self):
            if not self._local():
                return self._send("{}", code=403)
            url = urllib.parse.urlparse(self.path)
            try:
                size = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                size = -1
            if not 0 <= size <= _MAX_BODY:
                self.close_connection = True
                return self._send(json.dumps({"error": "the file is larger than 256 MB or its length is missing"}),
                                  code=413)
            body = self.rfile.read(size)
            try:
                if url.path == "/api/open":
                    out = _open(state, json.loads(body)["path"])
                elif url.path == "/api/upload":
                    name = os.path.basename(urllib.parse.parse_qs(url.query).get("name", ["board"])[0]) or "board"
                    path = os.path.join(state.tmp, name)
                    with open(path, "wb") as fh:
                        fh.write(body)
                    out = _open(state, path)
                elif url.path == "/api/guess":
                    from .project import guess_rail
                    req = json.loads(body)
                    out = {"rail": guess_rail(state.layouts[req["board"]], req["net"])}
                elif url.path == "/api/run":
                    req = json.loads(body)
                    board, project = req["board"], req["project"]
                    if not isinstance(project, dict):
                        raise ValueError("the project must be an object")
                    with state.lock:
                        if state.status.get("state") == "running":
                            raise RuntimeError("a run is already in progress")
                        state.status = {"state": "running", "message": "starting"}
                    threading.Thread(target=_run, args=(state, board, project), daemon=True).start()
                    out = {"ok": True}
                else:
                    return self._send("{}", code=404)
                self._send(json.dumps(out))
            except Exception as exc:
                msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
                self._send(json.dumps({"error": f"{type(exc).__name__}: {msg}"}))
    return Handler


def make_server(start=None, port=0):
    state = _State()
    srv = ThreadingHTTPServer(("127.0.0.1", port), _handler(state, start))
    srv.state = state
    return srv


def serve(start=None, port=0, open_browser=True):
    """Run the interface until interrupted."""
    srv = make_server(start, port)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"fempcb gui at {url}  (Ctrl-C to stop)")
    if open_browser:
        import webbrowser
        threading.Timer(0.4, webbrowser.open, args=(url,)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        import shutil
        shutil.rmtree(srv.state.tmp, ignore_errors=True)       # uploaded boards
    return 0
