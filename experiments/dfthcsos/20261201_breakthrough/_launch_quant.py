import subprocess, time
p = subprocess.Popen(
    ["python3", "-u", "/content/quantize_and_wire.py", "--cont-npz", "/content/V91_cont.npz", "--mode", "v91_wire"],
    stdout=open("/content/quant.log", "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
open("/content/quant.pid", "w").write(str(p.pid))
print("Launched quant PID:", p.pid)
time.sleep(8)
print("Alive:", p.poll() is None)
print(open("/content/quant.log").read()[-2500:])
