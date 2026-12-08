import os
pid = open("/content/b63.pid").read().strip() if os.path.exists("/content/b63.pid") else "?"
alive = os.path.exists(f"/proc/{pid}")
print(f"b63 PID={pid} alive={alive}")
print(open("/content/b63.log").read()[-3500:])
