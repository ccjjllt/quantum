import os, signal, subprocess, time
if os.path.exists("/content/wire.pid"):
    try:
        os.kill(int(open("/content/wire.pid").read().strip()), signal.SIGKILL)
    except Exception:
        pass
p = subprocess.Popen(
    ["python3", "-u", "/content/run_wire_v2.py"],
    stdout=open("/content/wire_v2.log", "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
open("/content/wire_v2.pid", "w").write(str(p.pid))
print("Launched wire_v2 PID:", p.pid)
time.sleep(8)
print("Alive:", p.poll() is None)
print(open("/content/wire_v2.log").read()[-2500:])
