import os
pid = open("/content/b63_v2.pid").read().strip() if os.path.exists("/content/b63_v2.pid") else "?"
print(f"b63_v2 PID={pid} alive={os.path.exists(f'/proc/{pid}')}")
print(open("/content/b63_v2.log").read()[-3500:])
