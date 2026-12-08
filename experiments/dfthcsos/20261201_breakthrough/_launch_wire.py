import subprocess, time
p = subprocess.Popen(
    ["python3", "-u", "/content/run_wire_v91.py"],
    stdout=open("/content/wire.log", "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
open("/content/wire.pid", "w").write(str(p.pid))
print("Launched wire PID:", p.pid)
time.sleep(6)
print("Alive:", p.poll() is None)
print(open("/content/wire.log").read()[-2000:])
