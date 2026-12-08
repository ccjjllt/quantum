import os, signal, subprocess, time
for pf in ("/content/b63.pid", "/content/b63_v2.pid", "/content/b63_v3.pid", "/content/turbo.pid"):
    if os.path.exists(pf):
        try: os.kill(int(open(pf).read().strip()), signal.SIGKILL)
        except Exception: pass
p = subprocess.Popen(
    ["python3", "-u", "/content/run_fp32_turbo.py"],
    stdout=open("/content/turbo.log", "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
open("/content/turbo.pid", "w").write(str(p.pid))
print("Launched turbo PID:", p.pid)
time.sleep(10)
print("Alive:", p.poll() is None)
print(open("/content/turbo.log").read()[-2500:])
