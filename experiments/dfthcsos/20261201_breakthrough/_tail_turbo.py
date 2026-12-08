import os
pid = open("/content/turbo.pid").read().strip() if os.path.exists("/content/turbo.pid") else "?"
print(f"turbo PID={pid} alive={os.path.exists(f'/proc/{pid}')}")
print(open("/content/turbo.log").read()[-4000:])
