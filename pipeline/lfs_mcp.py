"""Drive a running LichtFeld Studio through its MCP server (plain HTTP JSON-RPC; the plugin passes its own window's
address in SPLATPIPE_MCP_URL, else 127.0.0.1:45677/mcp, LichtFeld's default).

usage:
  python lfs_mcp.py tools                                  list the MCP tools
  python lfs_mcp.py call <tool> '<json arguments>'         call one tool, print its result
  python lfs_mcp.py train <dataset> <output> [--iterations 30000] [--strategy mcmc] [--pose-opt]
                                                           load a dataset, set the training options, start, follow it
"""
import argparse
import json
import os
import sys
import time
import urllib.request

ENDPOINT = os.environ.get("SPLATPIPE_MCP_URL", "").strip() or "http://127.0.0.1:45677/mcp"


def post(payload):
    req = urllib.request.Request(ENDPOINT, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        body = r.read()
    return json.loads(body) if body else {}


def call(method, params=None):
    r = post({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}})
    if "error" in r:
        raise RuntimeError(r["error"])
    return r.get("result", {})


def init():
    call("initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                        "clientInfo": {"name": "splatpipe", "version": "1"}})
    post({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})


def tool(name, **arguments):
    r = call("tools/call", {"name": name, "arguments": arguments})
    if r.get("isError"):
        raise RuntimeError(json.dumps(r)[:2000])
    return r.get("structuredContent", r)



_DOC = {"id": None}
MARK = "# SplatPipe runs its LichtFeld steps here. Your own scripts are never touched."


def run_python(code, timeout_ms=60000):
    """Run Python inside LichtFeld, in SplatPipe's own editor document (found by its first line, or made once),
    so the user's open scripts are never replaced."""
    if _DOC["id"] is None:
        try:
            for d in tool("editor_list_documents").get("documents", []):
                if str(tool("editor_get_code", document_id=d["document_id"]).get("text", "")).startswith(MARK):
                    _DOC["id"] = d["document_id"]
                    break
        except Exception:  # noqa: BLE001  (an older LichtFeld: make a new document)
            pass
    if _DOC["id"] is None:
        _DOC["id"] = tool("editor_new_document", code=MARK + "\n", mode="python")["document_id"]
    return tool("editor_run", document_id=_DOC["id"], code=MARK + "\n" + code, wait_for_completion=True,
                timeout_ms=timeout_ms)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tools", "call", "train"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--iterations", type=int, default=30000)
    ap.add_argument("--strategy", default="mcmc")
    ap.add_argument("--pose-opt", action="store_true")
    a = ap.parse_args()
    init()
    if a.cmd == "tools":
        for t in call("tools/list").get("tools", []):
            print(t["name"], "-", (t.get("description") or "").split("\n")[0][:110])
        return
    if a.cmd == "call":
        print(json.dumps(tool(a.args[0], **(json.loads(a.args[1]) if len(a.args) > 1 else {})), indent=1)[:6000])
        return
    dataset, output = a.args[0], a.args[1]
    print("[lfs] loading", dataset, flush=True)
    print(tool("scene_load_dataset", path=dataset, images_folder="images", min_track_length=0, output_path=output))
    tool("runtime_job_wait", job_id="import.dataset", until="inactive", timeout_ms=600000)
    values = {"strategy": a.strategy, "iterations": a.iterations}
    if a.pose_opt:
        values["pose_opt"] = True
    print("[lfs] params", tool("training_params_set", values=values), flush=True)
    print("[lfs] start", tool("training_start"), flush=True)
    last = -1
    while True:
        s = tool("training_get_state")
        it = s.get("iteration", 0)
        if it // 1000 != last // 1000 or not (s.get("is_running") or s.get("is_paused")):
            print(f"[lfs] iteration {it}/{a.iterations} loss {s.get('loss')} splats {s.get('num_gaussians', s.get('splats'))} "
                  f"running {s.get('is_running')}", flush=True)
            last = it
        if not (s.get("is_running") or s.get("is_paused")) and it > 0:
            break
        time.sleep(5)
    print("[lfs] DONE", json.dumps(s)[:1000], flush=True)


if __name__ == "__main__":
    sys.exit(main())
