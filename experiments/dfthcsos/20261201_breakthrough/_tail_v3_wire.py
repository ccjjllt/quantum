import os
pid = open("/content/wire_v3.pid").read().strip() if os.path.exists("/content/wire_v3.pid") else "?"
print(f"wire_v3 PID={pid} alive={os.path.exists(f'/proc/{pid}')}")
print(open("/content/wire_v3.log").read()[-3500:])
