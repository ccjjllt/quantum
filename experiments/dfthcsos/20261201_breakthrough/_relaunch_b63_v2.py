import os, signal, subprocess, time
if os.path.exists("/content/b63.pid"):
    try:
        os.kill(int(open("/content/b63.pid").read().strip()), signal.SIGKILL)
    except Exception:
        pass
p = subprocess.Popen(
    ["python3", "-u", "/content/run_b63_v2.py"],
    stdout=open("/content/b63_v2.log", "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
open("/content/b63_v2.pid", "w").write(str(p.pid))
print("Launched b63_v2 PID:", p.pid)
time.sleep(8)
print("Alive:", p.poll() is None)
print(open("/content/b63_v2.log").read()[-2500:])
