"""Start/stop only this Portfolio-CV-MVP instance."""
import argparse, os, sys, pathlib, subprocess, json, time, urllib.request, socket
ROOT=pathlib.Path(__file__).resolve().parents[1]
LOCAL=ROOT/"data/local"; LOCAL.mkdir(parents=True,exist_ok=True)
PIDFILE=LOCAL/"server.json"
PORT=int(os.environ.get("PORTFOLIO_PORT","8020"))
URL=f"http://127.0.0.1:{PORT}"
def own_running():
    try:
        req=urllib.request.Request(URL+"/healthz")
        with urllib.request.urlopen(req,timeout=2) as r:
            return json.load(r).get("service")=="Portfolio-CV-MVP"
    except Exception: return False
if len(sys.argv)>1 and sys.argv[1]=="stop":
    if not PIDFILE.exists(): print("Portfolio-CV-MVP: no recorded process.");sys.exit(0)
    data=json.loads(PIDFILE.read_text(encoding="utf-8"))
    # PID alone is not ownership evidence; inspect executable and command line.
    check=subprocess.run(["powershell","-NoProfile","-Command",f"$p=Get-CimInstance Win32_Process -Filter 'ProcessId = {int(data['pid'])}'; if($p){{$p | Select-Object ExecutablePath,CommandLine | ConvertTo-Json -Compress}}"],capture_output=True,text=True)
    try: proc=json.loads(check.stdout)
    except Exception: proc={}
    if str(proc.get("ExecutablePath","")).lower() not in {str(ROOT/"runtime/python.exe").lower(),str(ROOT/".venv/Scripts/python.exe").lower()} or "app.main:app" not in proc.get("CommandLine",""):
        print("Portfolio-CV-MVP: process not owned or already stopped; no process killed.");sys.exit(1)
    subprocess.run(["taskkill","/PID",str(data['pid']),"/T","/F"],check=True)
    PIDFILE.unlink(missing_ok=True);print("Portfolio-CV-MVP stopped.");sys.exit(0)
if own_running(): print(URL);sys.exit(0)
with socket.socket() as sock:
    if sock.connect_ex(("127.0.0.1",PORT))==0: raise SystemExit(f"Port {PORT} is occupied. No other application stopped.")
logs=ROOT/"logs";logs.mkdir(exist_ok=True)
env=os.environ.copy();env['PYTHONNOUSERSITE']='1';env['PYTHONPATH']=str(ROOT);env['UKZ17_MODEL_DIR']=str(ROOT/'models');env['PYTHONUTF8']='1'
with (logs/'stdout.log').open('ab') as out,(logs/'stderr.log').open('ab') as err:
    proc=subprocess.Popen([sys.executable,'-s','-B','-m','uvicorn','app.main:app','--host','127.0.0.1','--port',str(PORT)],cwd=ROOT,env=env,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
PIDFILE.write_text(json.dumps({'pid':proc.pid,'port':PORT,'root':str(ROOT)}),encoding='utf-8')
for _ in range(90):
    if own_running():
        print('Portfolio-CV-MVP ready: '+URL)
        if '--no-browser' not in sys.argv:
            import webbrowser;webbrowser.open(URL)
        sys.exit(0)
    if proc.poll() is not None: raise SystemExit('Startup failed. See logs/stderr.log.')
    time.sleep(1)
raise SystemExit('Startup timed out. See logs/stderr.log.')
