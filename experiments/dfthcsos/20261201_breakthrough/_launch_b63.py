import subprocess, time
p = subprocess.Popen(
    ["python3", "-u", "/content/run_b63_race.py"],
    stdout=open("/content/b63.log", "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
open("/content/b63.pid", "w").write(str(p.pid))
print("Launched b63 PID:", p.pid)
time.sleep(6)
print("Alive:", p.poll() is None)
print(open("/content/b63.log").read()[-2000:])
