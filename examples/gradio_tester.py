#!/usr/bin/env python3
"""Gradio tester for the TND C++ OpenAI-compatible HTTP server.

This is a STANDALONE client UI. It talks to the C++ server over plain HTTP
(`POST /v1/chat/completions`, SSE streaming) using only `gradio` + the Python
standard library — it does NOT import the `tnd` package, so it runs anywhere,
even on a box where the TND sidecar/driver is not installed. Point it at a
server on another host if you like.

---------------------------------------------------------------------------
Running the server it talks to (DEB install, systemd — recommended)
---------------------------------------------------------------------------
The C++ server is launched by `python -m tnd.serve` (it boots the embedded C++
HttpServer via the `_tnd_server` pybind module). Full details:
`docs/user/quickstart.md` and `docs/user/operations.md`. Quick path for a debug-built DEB:

  # 1. Build a DEBUG package and install it
  cmake -B build -DCMAKE_BUILD_TYPE=Debug \
        -DCMAKE_PREFIX_PATH="$(python3 -c 'import torch;print(torch.utils.cmake_prefix_path)')"
  cmake --build build -j"$(nproc)"
  ( cd build && cpack )                       # -> tensor-native-driver_*.deb
  sudo apt-get install -y ./build/tensor-native-driver_*.deb   # or: dpkg -i

  # 2. Pick the model / port (dpkg conffile — survives upgrades)
  sudoedit /etc/tnd-server/tnd-server.conf    # TND_MODEL=..., TND_PORT=8000

  # 3. Start it as a systemd service (now + on boot)
  sudo systemctl enable --now tnd-server
  sudo systemctl status tnd-server
  journalctl -u tnd-server -f                 # watch model load / requests

  # 4. Smoke-test the endpoint
  curl http://127.0.0.1:8000/health

The unit's default bind is 0.0.0.0:8000 (see tnd-server.conf), which is why
this app defaults to http://127.0.0.1:8000.

---------------------------------------------------------------------------
Running this tester
---------------------------------------------------------------------------
  pip install gradio
  python3 examples/gradio_tester.py           # -> http://localhost:7860

Set the "Server URL" field to wherever your server's /v1/chat/completions is.
Works with Gradio 5 and 6.
"""
from __future__ import annotations

import json
import os
import queue
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import gradio as gr


def _primary_ip() -> str:
    """Best-effort primary outbound IPv4 of this host (no packets sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def _public_ip() -> str:
    """Public IPv4 of this host. The tester + tnd-server share the box, but the
    user wants the public address (not 127.0.0.1) so the URL is the same one a
    remote client would use. Tries an echo service, then the primary NIC."""
    override = os.environ.get("TND_PUBLIC_IP")
    if override:
        return override.strip()
    for url in ("https://api.ipify.org", "https://ifconfig.me/ip"):
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                ip = r.read().decode("utf-8", "replace").strip()
                if ip:
                    return ip
        except (urllib.error.URLError, OSError):
            continue
    return _primary_ip()


PUBLIC_IP = _public_ip()
SERVER_PORT = int(os.environ.get("TND_PORT", "8000"))
DEFAULT_URL = f"http://{PUBLIC_IP}:{SERVER_PORT}/v1/chat/completions"

# Supported model families — a short list of small instruct models the
# server runs. Selecting one restarts the tnd-server
# systemd unit with that model. (label, hf_repo_id)
SUPPORTED_MODELS: list[tuple[str, str]] = [
    ("Qwen2.5 0.5B · Instruct", "Qwen/Qwen2.5-0.5B-Instruct"),
    ("Llama 3.2 1B · Instruct", "meta-llama/Llama-3.2-1B-Instruct"),
    ("Qwen2.5 3B · Instruct", "Qwen/Qwen2.5-3B-Instruct"),
    ("Mistral 7B · Instruct v0.3", "mistralai/Mistral-7B-Instruct-v0.3"),
    ("Llama 3.1 8B · Instruct", "meta-llama/Llama-3.1-8B-Instruct"),
]
DEFAULT_MODEL = SUPPORTED_MODELS[1][1]  # the quick-start model

# systemd unit + EnvironmentFile that `python -m tnd.serve` runs behind
# (docs/user/operations.md). Restarting requires sudo rights to edit the conf
# and manage the unit; run the tester on the server host with those rights, or
# set TND_MODEL in the conf and restart manually. Overridable for non-DEB setups.
SERVER_UNIT = os.environ.get("TND_SERVER_UNIT", "tnd-server")
SERVER_CONF = os.environ.get("TND_SERVER_CONF", "/etc/tnd-server/tnd-server.conf")
# First-run weight download + CUDA-graph capture can be slow (unit TimeoutStartSec=600).
LOAD_TIMEOUT_S = float(os.environ.get("TND_LOAD_TIMEOUT", "600"))


def _server_base(url: str) -> str:
    """Origin (scheme://host:port) for /health and /v1/models from a full URL."""
    return url.rsplit("/v1/", 1)[0].rstrip("/") or url


def _status_html(state: str, msg: str) -> str:
    color = {"ok": "#16a34a", "load": "#d97706", "err": "#dc2626"}.get(state, "#64748b")
    dot = {"ok": "●", "load": "◐", "err": "●"}.get(state, "○")
    return (
        "<div style='display:flex;align-items:center;gap:8px;font-size:0.9rem;"
        "padding:6px 4px'>"
        f"<span style='color:{color};font-size:1.05rem;line-height:1'>{dot}</span>"
        f"<span>{msg}</span></div>"
    )


def _health(base: str, timeout: float = 3.0) -> tuple[bool, str]:
    """(reachable, served_model_id) from GET /health; (False, '') when down."""
    try:
        with urllib.request.urlopen(base + "/health", timeout=timeout) as r:
            obj = json.loads(r.read().decode("utf-8", "replace"))
            return True, str(obj.get("model") or "")
    except (urllib.error.URLError, OSError, json.JSONDecodeError):
        return False, ""


def _model_matches(selected: str, served: str) -> bool:
    """True if the server's reported model id corresponds to the selection.
    The server reports the repo id or a snapshot path; compare on the repo name."""
    if not served:
        return False
    name = selected.rsplit("/", 1)[-1].lower()
    return name in served.lower()


def _unit_installed() -> bool:
    """Whether the systemd unit exists (so a restart is even possible here)."""
    try:
        r = subprocess.run(
            ["systemctl", "list-unit-files", f"{SERVER_UNIT}.service"],
            capture_output=True, timeout=5.0,
        )
        return r.returncode == 0 and SERVER_UNIT.encode() in r.stdout
    except (OSError, subprocess.SubprocessError):
        return False


def _restart_with_model(model: str) -> tuple[bool, str]:
    """Set TND_MODEL in the EnvironmentFile and restart the systemd unit (the
    full driver + server). Returns (ok, detail). Needs sudo on the conf + unit."""
    try:
        try:
            existing = Path(SERVER_CONF).read_text()
        except (FileNotFoundError, PermissionError, OSError):
            existing = ""
        lines, replaced = [], False
        for ln in existing.splitlines():
            if ln.strip().startswith("TND_MODEL="):
                lines.append(f"TND_MODEL={model}")
                replaced = True
            else:
                lines.append(ln)
        if not replaced:
            lines.append(f"TND_MODEL={model}")
        new_conf = "\n".join(lines).rstrip("\n") + "\n"
        w = subprocess.run(["sudo", "tee", SERVER_CONF], input=new_conf.encode(),
                           capture_output=True, timeout=15.0)
        if w.returncode != 0:
            return False, (w.stderr.decode("utf-8", "replace").strip()
                           or f"could not write {SERVER_CONF}")
        r = subprocess.run(["sudo", "systemctl", "restart", SERVER_UNIT],
                           capture_output=True, timeout=30.0)
        if r.returncode != 0:
            return False, (r.stderr.decode("utf-8", "replace").strip()
                           or f"could not restart {SERVER_UNIT}")
        return True, f"{SERVER_UNIT} restarting"
    except (OSError, subprocess.SubprocessError) as e:
        return False, str(e)


def _load_worker(server_url: str, model: str, q: "queue.Queue[str | None]") -> None:
    """Runs in a background thread: restart the service with `model`, then poll
    /health until it serves `model`. Pushes status HTML into `q`, None at end."""
    base = _server_base(server_url)
    if not _unit_installed():
        q.put(_status_html(
            "err",
            f"Selected <b>{model}</b>, but the <code>{SERVER_UNIT}</code> service "
            f"is not installed on this host — cannot restart it. Launch it with "
            f"<code>--model {model}</code> (see docs/user/quickstart.md)."))
        q.put(None)
        return
    q.put(_status_html("load", f"Restarting <code>{SERVER_UNIT}</code> with "
                               f"<b>{model}</b>…"))
    ok, detail = _restart_with_model(model)
    if not ok:
        q.put(_status_html(
            "err",
            f"Could not restart <code>{SERVER_UNIT}</code>: {detail}. "
            f"Needs sudo rights on <code>{SERVER_CONF}</code> + the unit, or set "
            f"<code>TND_MODEL={model}</code> there and restart manually."))
        q.put(None)
        return
    start = time.perf_counter()
    time.sleep(2.0)  # grace: let the old process exit before we trust /health
    while True:
        elapsed = time.perf_counter() - start
        reachable, served = _health(base)
        if reachable and _model_matches(model, served):
            q.put(_status_html("ok", f"Ready — serving <b>{served}</b> "
                                     f"(loaded in {elapsed:.0f}s)"))
            break
        if elapsed > LOAD_TIMEOUT_S:
            if reachable:
                q.put(_status_html(
                    "err", f"Service is up but serving <b>{served or '?'}</b>, "
                           f"not <b>{model}</b>. Check "
                           f"<code>journalctl -u {SERVER_UNIT}</code>."))
            else:
                q.put(_status_html(
                    "err", f"Timed out after {elapsed:.0f}s waiting for "
                           f"<code>{SERVER_UNIT}</code>. Check "
                           f"<code>journalctl -u {SERVER_UNIT}</code>."))
            break
        q.put(_status_html("load", f"Downloading / loading <b>{model}</b>… "
                                   f"({elapsed:.0f}s) — server not ready yet"))
        time.sleep(2.0)
    q.put(None)


def load_model(server_url: str, model: str):
    """Dropdown handler: drive the restart+poll in a background thread and
    stream its status into the indicator (generator relays the worker's queue)."""
    if not model or not model.strip():
        yield _status_html("err", "No model selected")
        return
    # Restart only for a curated supported pick — a custom-typed value just
    # reports current readiness (no service restart). Also makes the .change
    # wiring safe: editing the box to a free-form id never restarts the driver.
    if model not in {v for _, v in SUPPORTED_MODELS}:
        yield probe_status(server_url, model)
        return
    # If the server already serves this model, do not bounce it — re-selecting
    # the current model is a no-op, and this also makes any initial-render
    # .change (with the default value) harmless. Empirically Gradio 6 does not
    # fire .change on load, but this keeps the behavior correct either way.
    reachable, served = _health(_server_base(server_url))
    if reachable and _model_matches(model, served):
        yield _status_html("ok", f"Ready — serving <b>{served}</b>")
        return
    q: "queue.Queue[str | None]" = queue.Queue()
    threading.Thread(target=_load_worker, args=(server_url, model, q),
                     daemon=True).start()
    while True:
        item = q.get()
        if item is None:
            return
        yield item


def probe_status(server_url: str, model: str) -> str:
    """Non-mutating readiness check (on load / URL change) — no restart."""
    base = _server_base(server_url)
    reachable, served = _health(base)
    if not reachable:
        return _status_html(
            "err", f"Server not reachable at <code>{base}</code>. Pick a model "
                   f"to (re)start <code>{SERVER_UNIT}</code> with it.")
    if _model_matches(model, served):
        return _status_html("ok", f"Ready — serving <b>{served}</b>")
    return _status_html(
        "load", f"Serving <b>{served}</b>. Select <b>{model}</b> to restart "
                f"the driver + service with it.")


# Gradio 6 moved theme/css from Blocks() to launch() and made the "messages"
# chat format the default (dropping Chatbot(type=...)). Detect once and adapt
# so this single file runs on both Gradio 5 and 6.
_GR_MAJOR = int(gr.__version__.split(".")[0])

CUSTOM_CSS = """
.metrics-row { gap: 12px; margin-top: 6px; }
.metric-card {
    background: var(--background-fill-secondary);
    border: 1px solid var(--border-color-primary);
    border-radius: 12px; padding: 14px 16px; text-align: center; min-width: 0;
}
.metric-label {
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em;
    text-transform: uppercase; color: var(--body-text-color-subdued); margin-bottom: 4px;
}
.metric-value {
    font-size: 1.6rem; font-weight: 700; line-height: 1.1;
    color: var(--primary-500); font-variant-numeric: tabular-nums;
}
.metric-unit { font-size: 0.8rem; font-weight: 500; color: var(--body-text-color-subdued); }
"""


def _make_chatbot(**kw):
    """Chatbot in messages mode, compatible with Gradio 5 and 6."""
    if _GR_MAJOR < 6:
        kw["type"] = "messages"  # explicit on 5; default (and removed) on 6
    return gr.Chatbot(**kw)


def _metric(label: str, value: str, unit: str = "") -> str:
    unit_html = f" <span class='metric-unit'>{unit}</span>" if unit else ""
    return (
        f"<div class='metric-card'><div class='metric-label'>{label}</div>"
        f"<div class='metric-value'>{value}{unit_html}</div></div>"
    )


def _metrics(status="Ready", ttft="—", tps="—", total="—", toks="—"):
    """The 5 metric-card HTML strings, in dashboard order."""
    return (
        _metric("Status", status),
        _metric("TTFT", ttft, "s"),
        _metric("Throughput", tps, "tok/s"),
        _metric("Total", total, "s"),
        _metric("Output", toks, "tok"),
    )


def respond(
    user_msg: str,
    history: list,
    server_url: str,
    model_name: str,
    system_prompt: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    stream: bool = True,
):
    """Stream one chat completion from the C++ server; yield live UI + metrics.

    `history` is a Gradio messages list of {"role","content"} dicts. In stream
    mode the C++ server emits no `usage`, so output tokens are counted by tallying
    content chunks (the server's own proxy); in non-stream mode the exact
    `usage.completion_tokens` from the final JSON is reported instead.
    """
    history = list(history or [])
    if not user_msg or not user_msg.strip():
        yield history, "", *_metrics(status="Idle")
        return

    messages = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history)
    messages.append({"role": "user", "content": user_msg})

    payload = {
        "model": model_name or "tnd",
        "messages": messages,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_tokens": int(max_tokens),
        "stream": bool(stream),
    }

    history.append({"role": "user", "content": user_msg})
    history.append({"role": "assistant", "content": ""})
    yield history, "", *_metrics(status="Connecting…")

    req = urllib.request.Request(
        server_url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )

    start = time.perf_counter()
    first_tok_t = None
    text = ""
    n_chunks = 0
    finish_reason = ""

    try:
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            if not stream:
                body = resp.read().decode("utf-8", errors="replace")
            else:
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    ch0 = choices[0]
                    if ch0.get("finish_reason"):
                        finish_reason = ch0["finish_reason"]
                    delta = (ch0.get("delta") or {}).get("content") or ""
                    if not delta:
                        continue
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    text += delta
                    n_chunks += 1
                    history[-1]["content"] = text
                    now = time.perf_counter()
                    ttft = first_tok_t - start
                    gen = now - first_tok_t
                    tps = n_chunks / gen if gen > 0 else 0.0
                    yield history, "", *_metrics(
                        status="Streaming", ttft=f"{ttft:.3f}", tps=f"{tps:.1f}",
                        total=f"{now - start:.2f}", toks=str(n_chunks),
                    )
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:500]
        history[-1]["content"] = f"**HTTP {e.code}** from server:\n\n```\n{body}\n```"
        yield history, "", *_metrics(status=f"HTTP {e.code}")
        return
    except (urllib.error.URLError, OSError) as e:
        base = server_url.rsplit("/v1/", 1)[0]
        history[-1]["content"] = (
            f"**Could not reach the server** at `{server_url}`.\n\n`{e}`\n\n"
            f"Is the C++ server running? Try `curl {base}/health`."
        )
        yield history, "", *_metrics(status="No connection")
        return

    if not stream:
        total = time.perf_counter() - start
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            history[-1]["content"] = f"**Bad JSON from server:**\n\n```\n{body[:500]}\n```"
            yield history, "", *_metrics(status="Bad response", total=f"{total:.2f}")
            return
        ch0 = (obj.get("choices") or [{}])[0]
        text = (ch0.get("message") or {}).get("content") or ""
        finish_reason = ch0.get("finish_reason") or ""
        ctoks = (obj.get("usage") or {}).get("completion_tokens")
        history[-1]["content"] = text or "_(server returned no content)_"
        n = ctoks if isinstance(ctoks, int) else 0
        tps = n / total if total > 0 and n else 0.0
        status = f"Done ({finish_reason})" if finish_reason else "Done"
        yield history, "", *_metrics(
            status=status, ttft="n/a",
            tps=f"{tps:.1f}" if n else "—",
            total=f"{total:.2f}",
            toks=str(ctoks) if ctoks is not None else "—",
        )
        return

    total = time.perf_counter() - start
    if first_tok_t is None:
        history[-1]["content"] = "_(server returned no tokens)_"
        yield history, "", *_metrics(status="Empty", total=f"{total:.2f}", toks="0")
        return
    ttft = first_tok_t - start
    gen = total - ttft
    tps = n_chunks / gen if gen > 0 else 0.0
    status = f"Done ({finish_reason})" if finish_reason else "Done"
    yield history, "", *_metrics(
        status=status, ttft=f"{ttft:.3f}", tps=f"{tps:.1f}",
        total=f"{total:.2f}", toks=str(n_chunks),
    )


theme = gr.themes.Ocean(
    primary_hue="indigo",
    secondary_hue="slate",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
)

# theme/css live on Blocks (Gradio 5) or launch (Gradio 6).
_blocks_kw = {} if _GR_MAJOR >= 6 else {"theme": theme, "css": CUSTOM_CSS}

with gr.Blocks(title="TND C++ Server Tester", fill_height=True, **_blocks_kw) as demo:
    gr.Markdown(
        "# 🚀 TND C++ Server Tester\n"
        "Direct HTTP client for the TND C++ OpenAI server — streams the response "
        "and reports decode metrics. No Python sidecar required."
    )

    with gr.Row():
        with gr.Column(scale=1, min_width=280):
            with gr.Accordion("⚙️  Server", open=True):
                server_url = gr.Textbox(
                    label="Server URL", value=DEFAULT_URL,
                    info="The C++ server's /v1/chat/completions endpoint",
                )
                model_name = gr.Dropdown(
                    label="Model",
                    choices=SUPPORTED_MODELS,
                    value=DEFAULT_MODEL,
                    allow_custom_value=True,
                    info="Supported families (docs/user/supported-models.md). Picking one "
                         "restarts the driver + service with it.",
                )
                model_status = gr.HTML()
                system_prompt = gr.Textbox(
                    label="System prompt", lines=3,
                    value="You are a helpful, concise assistant served by the TND C++ engine.",
                )
            with gr.Accordion("🎛️  Sampling", open=True):
                temperature = gr.Slider(0.0, 2.0, value=0.7, step=0.05, label="Temperature")
                top_p = gr.Slider(0.0, 1.0, value=1.0, step=0.05, label="Top-p")
                max_tokens = gr.Slider(1, 4096, value=256, step=1, label="Max tokens")
                stream_toggle = gr.Checkbox(
                    value=True, label="Stream tokens",
                    info="Off: one-shot request; reports the server's exact usage.completion_tokens",
                )

        with gr.Column(scale=3):
            chatbot = _make_chatbot(label="Conversation", height=460, avatar_images=(None, "🚀"))
            with gr.Row():
                msg = gr.Textbox(
                    show_label=False, scale=8, container=False,
                    placeholder="Ask something, then press Enter…",
                )
                send = gr.Button("Send", variant="primary", scale=1, min_width=90)
                clear = gr.Button("Clear", scale=1, min_width=80)

            with gr.Row(elem_classes="metrics-row"):
                m_status = gr.HTML()
                m_ttft = gr.HTML()
                m_tps = gr.HTML()
                m_total = gr.HTML()
                m_toks = gr.HTML()

    metric_outs = [m_status, m_ttft, m_tps, m_total, m_toks]
    demo.load(lambda: list(_metrics()), outputs=metric_outs)
    # Initial readiness (no restart) + refresh when the server URL is edited.
    demo.load(probe_status, inputs=[server_url, model_name], outputs=model_status)
    server_url.change(probe_status, inputs=[server_url, model_name], outputs=model_status)
    # Choosing a supported model restarts the driver + service with it and
    # streams the download/load indicator until /health reports it ready (runs
    # threaded). .change (not .select) avoids cross-version SelectData arg
    # injection; the handler guards so a custom-typed id never restarts.
    model_name.change(load_model, inputs=[server_url, model_name], outputs=model_status)

    inputs = [msg, chatbot, server_url, model_name, system_prompt, temperature, top_p, max_tokens, stream_toggle]
    outputs = [chatbot, msg, *metric_outs]
    send.click(respond, inputs=inputs, outputs=outputs)
    msg.submit(respond, inputs=inputs, outputs=outputs)
    clear.click(lambda: ([], "", *_metrics()), outputs=outputs)


if __name__ == "__main__":
    _launch_kw = {"server_name": "0.0.0.0", "server_port": 7860}
    if _GR_MAJOR >= 6:
        _launch_kw["theme"] = theme
        _launch_kw["css"] = CUSTOM_CSS
    demo.launch(**_launch_kw)
