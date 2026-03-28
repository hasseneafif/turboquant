"""Launch the TurboQuant app (backend + frontend)."""
import subprocess
import sys

if __name__ == "__main__":
    print("Starting TurboQuant Semantic Search on http://localhost:8000")
    print("  Frontend: http://localhost:8000")
    print("  API docs: http://localhost:8000/docs")
    print()
    subprocess.run(
        [sys.executable, "-m", "uvicorn", "app.main:app",
         "--reload", "--port", "8000"],
        cwd=sys.path[0] or ".",
    )
