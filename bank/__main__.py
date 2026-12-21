"""Локальная лаборатория, один процесс на группу."""
import uvicorn

from .server import app, staff_key

print("API банка → http://127.0.0.1:8005/docs")
print(f"Только для сотрудника → http://127.0.0.1:8005/#{staff_key}", flush=True)
uvicorn.run(app, host="127.0.0.1", port=8005)
