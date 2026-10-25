"""Minimal local stand-in for the DeepEyesV2 Jupyter code sandbox (github.com/ChenShawn/MultiModal-Jupyter-Sandbox, no LICENSE file,
so NOT vendored; this is an independent re-implementation of the same contract): persistent namespace across calls, stdout/stderr
capture, every plt.show() figure returned as a PNG. Runs as a subprocess without GPU, protocol = one JSON line in / one JSON line out.
Guard (approximation of the sandbox's 'safe prefix'): destructive os/shutil/subprocess functions are disabled, address space capped."""
import sys, os, io, json, base64, signal, traceback, resource, contextlib
os.environ["CUDA_VISIBLE_DEVICES"] = ""
resource.setrlimit(resource.RLIMIT_AS, (12 << 30, 12 << 30))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shutil, subprocess
def _deny(*a, **k): raise PermissionError("disabled in sandbox")
for _n in ["remove", "unlink", "rmdir", "removedirs", "rename", "system", "kill", "fork", "execv", "execvp", "popen", "chmod", "chown"]:
    if hasattr(os, _n): setattr(os, _n, _deny)
shutil.rmtree = _deny; shutil.move = _deny; subprocess.Popen = _deny; subprocess.run = _deny; subprocess.call = _deny
_figs = []
def _show(*a, **k):
    for num in plt.get_fignums():
        buf = io.BytesIO(); plt.figure(num).savefig(buf, format="png", bbox_inches="tight"); _figs.append(base64.b64encode(buf.getvalue()).decode())
    plt.close("all")
plt.show = _show
G = {"__name__": "__main__"}
class _TO(Exception): pass
def _alarm(*a): raise _TO()
signal.signal(signal.SIGALRM, _alarm)
out = sys.stdout  # real channel
for line in sys.stdin:
    req = json.loads(line); _figs.clear(); so, se = io.StringIO(), io.StringIO(); status = "success"
    signal.alarm(int(req.get("timeout", 200)))
    try:
        with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
            exec(compile(req["code"], "<cell>", "exec"), G)
    except _TO: status = "error"; se.write("TimeoutError: code execution timed out\n")
    except BaseException: status = "error"; se.write(traceback.format_exc(limit=3))
    finally: signal.alarm(0)
    out.write(json.dumps({"status": status, "stdout": so.getvalue()[-4000:], "stderr": se.getvalue()[-4000:], "images": list(_figs)}) + "\n"); out.flush()
