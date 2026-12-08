import os
pid = open("/content/wire_v2.pid").read().strip() if os.path.exists("/content/wire_v2.pid") else "?"
print(f"wire_v2 PID={pid} alive={os.path.exists(f'/proc/{pid}')}")
print(open("/content/wire_v2.log").read()[-3500:])
