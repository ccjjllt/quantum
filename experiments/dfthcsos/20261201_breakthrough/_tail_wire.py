import os
pid = open("/content/wire.pid").read().strip() if os.path.exists("/content/wire.pid") else "?"
alive = os.path.exists(f"/proc/{pid}")
print(f"wire PID={pid} alive={alive}")
print(open("/content/wire.log").read()[-3500:])
