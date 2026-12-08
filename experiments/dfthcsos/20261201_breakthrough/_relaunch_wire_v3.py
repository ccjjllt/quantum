import os, signal, subprocess, time
for pf in ("/content/wire.pid", "/content/wire_v2.pid", "/content/wire_v3.pid"):
    if os.path.exists(pf):
        try: os.kill(int(open(pf).read().strip()), signal.SIGKILL)
        except Exception: pass
p = subprocess.Popen(
    ["python3", "-u", "/content/run_wire_v3.py"],
    stdout=open("/content/wire_v3.log", "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
open("/content/wire_v3.pid", "w").write(str(p.pid))
print("Launched wire_v3 PID:", p.pid)
time.sleep(8)
print("Alive:", p.poll() is None)
print(open("/content/wire_v3.log").read()[-2000:])
