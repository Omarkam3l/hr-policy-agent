"""Modern Gradio web interface for the Northstar Orbit HR Policy RAG Assistant.

Run locally:
    python src/hr_policy_rag/app.py

Deployed on Render:
    Binds 0.0.0.0:$PORT automatically (defaults to 7860 locally).
"""

from __future__ import annotations

import os
import sys
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Iterator

# Allow running directly via `python src/hr_policy_rag/app.py` without PYTHONPATH
_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import gradio as gr
from gradio import ChatMessage

try:
    import spaces  # Available on Hugging Face ZeroGPU Spaces
except ImportError:
    spaces = None

from hr_policy_rag.assisstant import config
from hr_policy_rag.assisstant.logging_config import configure_logging
from hr_policy_rag.assisstant.pipeline import ask, build_hr_assistant
from hr_policy_rag.assisstant.tracing import is_langsmith_tracing_enabled

configure_logging()

QUICK_PROMPTS: list[tuple[str, str]] = [
    ("Annual Leave", "How many annual leave days do full-time employees get, and how does tenure affect it?"),
    ("Remote Work", "What is the remote and hybrid work policy, including core collaboration hours?"),
    ("Sick Leave", "How many sick days do I get and when is a doctor's note required?"),
    ("Probation Period", "How long is the probation period and what is the notice period during probation?"),
    ("Expenses & Travel", "What are the rules for expense reimbursement and business travel?"),
    ("Resignation & Exit", "What is the notice period and offboarding process when resigning?"),
]

HEAD_HTML = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap" rel="stylesheet">
<script>
  // Ensure dark theme on initial paint for consistent modern SaaS aesthetic
  document.documentElement.classList.add('dark');
</script>
"""

CUSTOM_CSS = """
:root {
  --hr-bg: #080a10;
  --hr-surface: rgba(16, 20, 32, 0.78);
  --hr-surface-strong: #121726;
  --hr-border: rgba(148, 163, 184, 0.14);
  --hr-border-hover: rgba(129, 140, 248, 0.45);
  --hr-text: #f8fafc;
  --hr-muted: #94a3b8;
  --hr-accent: #6366f1;
  --hr-accent-2: #8b5cf6;
  --hr-cyan: #22d3ee;
  --hr-green: #10b981;
  --spring-ease: linear(
    0, 0.009, 0.035 2.1%, 0.141, 0.281 6.7%, 0.723 12.9%, 0.938 16.7%,
    1.017, 1.077, 1.121, 1.149 24.3%, 1.159, 1.163, 1.161, 1.154 29.9%,
    1.129 32.8%, 1.051 39.6%, 1.017 43.1%, 0.991, 0.977 51%, 0.974 53.8%,
    0.975 57.1%, 0.997 69.8%, 1.003 76.9%, 1.004 83.8%, 1
  );
}

/* Base canvas with subtle ambient radial mesh */
body,
.gradio-container {
  background-color: var(--hr-bg) !important;
  background-image:
    radial-gradient(ellipse 80% 50% at 20% -10%, rgba(99, 102, 241, 0.16), transparent 60%),
    radial-gradient(ellipse 60% 45% at 88% 12%, rgba(139, 92, 246, 0.12), transparent 55%),
    radial-gradient(ellipse 50% 40% at 50% 105%, rgba(34, 211, 238, 0.08), transparent 55%) !important;
  color: var(--hr-text) !important;
  font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
  min-height: 100vh !important;
}

footer {
  display: none !important;
}

/* Main workspace shell */
#hr-main-shell {
  max-width: 980px;
  margin: 0 auto;
  width: 100%;
  padding: 10px 18px 18px;
  gap: 14px;
}

/* Top glass header bar */
.hr-topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 14px 20px;
  border-radius: 18px;
  background: var(--hr-surface);
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  border: 1px solid var(--hr-border);
  box-shadow: 0 12px 36px rgba(0, 0, 0, 0.32), inset 0 1px 0 rgba(255, 255, 255, 0.05);
  transition: opacity 0.4s ease-out, translate 0.4s ease-out;
}

@starting-style {
  .hr-topbar {
    opacity: 0;
    translate: 0 -10px;
  }
}

.hr-brand {
  display: flex;
  align-items: center;
  gap: 13px;
}

.hr-logo {
  width: 40px;
  height: 40px;
  border-radius: 12px;
  background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 55%, #06b6d4 100%);
  display: grid;
  place-items: center;
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-weight: 800;
  font-size: 15px;
  letter-spacing: -0.02em;
  color: #ffffff;
  box-shadow: 0 8px 24px rgba(99, 102, 241, 0.35);
  flex-shrink: 0;
}

.hr-title {
  margin: 0;
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 17px;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: #f8fafc;
  line-height: 1.2;
}

.hr-subtitle {
  margin: 2px 0 0;
  font-size: 12.5px;
  color: var(--hr-muted);
}

.hr-badges {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.hr-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 11px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 500;
  font-family: 'JetBrains Mono', monospace;
  background: rgba(15, 23, 42, 0.75);
  border: 1px solid var(--hr-border);
  color: #cbd5e1;
}

.hr-dot {
  width: 7px;
  height: 7px;
  border-radius: 999px;
  background: #64748b;
  flex-shrink: 0;
}

.hr-dot.active {
  background: var(--hr-green);
  box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.55);
}

@media (prefers-reduced-motion: no-preference) {
  .hr-dot.active {
    animation: hr-pulse 2.4s ease-in-out infinite;
  }
}

@keyframes hr-pulse {
  0%, 100% {
    box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.5);
  }
  55% {
    box-shadow: 0 0 0 6px rgba(16, 185, 129, 0);
  }
}

/* Chatbot glass container */
#hr-chatbot {
  border-radius: 22px !important;
  background: var(--hr-surface) !important;
  backdrop-filter: blur(18px) !important;
  -webkit-backdrop-filter: blur(18px) !important;
  border: 1px solid var(--hr-border) !important;
  box-shadow: 0 20px 60px rgba(0, 0, 0, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.04) !important;
  overflow: hidden !important;
}

/* Empty state welcome hero */
.hr-empty-hero {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  padding: 36px 20px 24px;
  max-width: 560px;
  margin: 0 auto;
  transition: opacity 0.45s ease-out, translate 0.45s ease-out;
}

@starting-style {
  .hr-empty-hero {
    opacity: 0;
    translate: 0 14px;
  }
}

.hr-hero-chip {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 6px 14px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
  color: #c7d2fe;
  background: rgba(99, 102, 241, 0.14);
  border: 1px solid rgba(129, 140, 248, 0.3);
  margin-bottom: 16px;
}

.hr-hero-heading {
  margin: 0 0 10px;
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 28px;
  font-weight: 800;
  letter-spacing: -0.03em;
  line-height: 1.18;
  background: linear-gradient(135deg, #ffffff 0%, #c7d2fe 55%, #67e8f9 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}

.hr-hero-sub {
  margin: 0;
  font-size: 14px;
  line-height: 1.6;
  color: var(--hr-muted);
}

/* Animated chat message bubbles (compositor-only opacity + translate) */
#hr-chatbot .message-row,
#hr-chatbot .message {
  transition: opacity 0.32s ease-out, translate 0.32s ease-out;
}

@media (prefers-reduced-motion: no-preference) {
  #hr-chatbot .message-row {
    animation: hr-msg-in 0.34s cubic-bezier(0.22, 1, 0.36, 1) both;
  }
}

@keyframes hr-msg-in {
  from {
    opacity: 0;
    translate: 0 12px;
  }
  to {
    opacity: 1;
    translate: 0 0;
  }
}

#hr-chatbot .message.user {
  background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
  border: 1px solid rgba(255, 255, 255, 0.14) !important;
  color: #ffffff !important;
  border-radius: 18px 18px 4px 18px !important;
  box-shadow: 0 8px 24px rgba(79, 70, 229, 0.28) !important;
}

#hr-chatbot .message.bot {
  background: rgba(23, 29, 46, 0.92) !important;
  border: 1px solid var(--hr-border) !important;
  color: #e2e8f0 !important;
  border-radius: 18px 18px 18px 4px !important;
  box-shadow: 0 6px 20px rgba(0, 0, 0, 0.22) !important;
}

/* Floating composer bar */
#hr-composer {
  background: rgba(15, 20, 34, 0.88) !important;
  backdrop-filter: blur(20px) !important;
  -webkit-backdrop-filter: blur(20px) !important;
  border: 1px solid var(--hr-border) !important;
  border-radius: 20px !important;
  padding: 8px 10px 8px 14px !important;
  align-items: center !important;
  gap: 10px !important;
  box-shadow: 0 14px 40px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.04) !important;
  transition: border-color 0.22s ease, box-shadow 0.22s ease;
}

#hr-composer:focus-within {
  border-color: rgba(129, 140, 248, 0.6) !important;
  box-shadow: 0 16px 44px rgba(0, 0, 0, 0.46), 0 0 0 3px rgba(99, 102, 241, 0.18) !important;
}

#hr-input,
#hr-input textarea {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  color: #f8fafc !important;
  font-size: 14.5px !important;
}

#hr-input textarea::placeholder {
  color: #64748b !important;
}

/* Primary send button with spring micro-interaction */
#hr-send-btn {
  background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
  border: 1px solid rgba(255, 255, 255, 0.14) !important;
  color: #ffffff !important;
  border-radius: 14px !important;
  font-weight: 600 !important;
  min-width: 92px !important;
  height: 44px !important;
  box-shadow: 0 8px 22px rgba(99, 102, 241, 0.35) !important;
  transition: background 0.2s ease, box-shadow 0.2s ease, translate 0.35s cubic-bezier(0.34, 1.56, 0.64, 1), scale 0.35s cubic-bezier(0.34, 1.56, 0.64, 1);
  transition-timing-function: ease, ease, var(--spring-ease), var(--spring-ease);
}

#hr-send-btn:hover {
  box-shadow: 0 12px 28px rgba(99, 102, 241, 0.5) !important;
  translate: 0 -1px;
  scale: 1.02;
}

#hr-send-btn:active {
  scale: 0.97;
  translate: 0 0;
}

/* Sidebar styling */
.sidebar-parent,
aside.sidebar {
  background: rgba(10, 13, 22, 0.94) !important;
  border-right: 1px solid var(--hr-border) !important;
  backdrop-filter: blur(18px) !important;
}

.hr-side-section {
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #64748b;
  margin: 14px 0 6px;
}

.hr-side-card {
  padding: 12px 14px;
  border-radius: 14px;
  background: rgba(18, 23, 38, 0.85);
  border: 1px solid var(--hr-border);
  font-size: 12.5px;
  color: #cbd5e1;
  line-height: 1.55;
}

.hr-side-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 5px 0;
  border-bottom: 1px solid rgba(148, 163, 184, 0.08);
  font-size: 12px;
}

.hr-side-row:last-child {
  border-bottom: none;
}

.hr-side-key {
  color: var(--hr-muted);
}

.hr-side-val {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11.5px;
  color: #e2e8f0;
}

/* Quick-prompt buttons in sidebar */
.hr-quick-btn {
  justify-content: flex-start !important;
  text-align: left !important;
  background: rgba(18, 23, 38, 0.72) !important;
  border: 1px solid var(--hr-border) !important;
  color: #e2e8f0 !important;
  border-radius: 12px !important;
  font-size: 13px !important;
  font-weight: 500 !important;
  padding: 10px 12px !important;
  transition: background-color 0.2s ease, border-color 0.2s ease, translate 0.35s cubic-bezier(0.34, 1.56, 0.64, 1);
  transition-timing-function: ease, ease, var(--spring-ease);
}

.hr-quick-btn:hover {
  background: rgba(99, 102, 241, 0.14) !important;
  border-color: var(--hr-border-hover) !important;
  translate: 3px 0;
}

#hr-new-chat-btn {
  background: rgba(99, 102, 241, 0.14) !important;
  border: 1px solid rgba(129, 140, 248, 0.35) !important;
  color: #e0e7ff !important;
  border-radius: 12px !important;
  font-weight: 600 !important;
  transition: background-color 0.2s ease, border-color 0.2s ease, scale 0.3s cubic-bezier(0.34, 1.56, 0.64, 1);
  transition-timing-function: ease, ease, var(--spring-ease);
}

#hr-new-chat-btn:hover {
  background: rgba(99, 102, 241, 0.24) !important;
  border-color: rgba(129, 140, 248, 0.6) !important;
  scale: 1.015;
}

/* Reduced motion: disable spatial transforms while keeping color/border transitions */
@media (prefers-reduced-motion: reduce) {
  .hr-topbar,
  .hr-empty-hero,
  #hr-send-btn,
  .hr-quick-btn,
  #hr-new-chat-btn {
    translate: none !important;
    scale: none !important;
    transition: background-color 0.15s ease, border-color 0.15s ease, opacity 0.15s ease !important;
  }

  @starting-style {
    .hr-topbar,
    .hr-empty-hero {
      translate: none;
    }
  }
}

/* Clean custom scrollbars */
* {
  scrollbar-width: thin;
  scrollbar-color: rgba(148, 163, 184, 0.25) transparent;
}
"""


@lru_cache(maxsize=1)
def get_assistant():
    """Build the guarded HR assistant and semantic cache once per server process."""
    return build_hr_assistant()


def _new_thread_id() -> str:
    return f"web-{uuid.uuid4().hex[:10]}"


def _topbar_html() -> str:
    tracing_on = is_langsmith_tracing_enabled()
    dot_cls = "hr-dot active" if tracing_on else "hr-dot"
    trace_label = f"LangSmith: {config.LANGSMITH_PROJECT}" if tracing_on else "LangSmith: OFF"
    return f"""
    <div class="hr-topbar">
      <div class="hr-brand">
        <div class="hr-logo">HR</div>
        <div>
          <h1 class="hr-title">Northstar Orbit · HR Policy Assistant</h1>
          <p class="hr-subtitle">Hybrid semantic + BM25 search with Jina reranking and grounded citations</p>
        </div>
      </div>
      <div class="hr-badges">
        <span class="hr-pill"><span class="{dot_cls}"></span>{trace_label}</span>
        <span class="hr-pill">{config.LLM_MODEL_NAME}</span>
      </div>
    </div>
    """


def _sidebar_status_html() -> str:
    tracing_on = is_langsmith_tracing_enabled()
    tracing_text = "Active" if tracing_on else "Off"
    return f"""
    <div class="hr-side-section">Stack Status</div>
    <div class="hr-side-card">
      <div class="hr-side-row"><span class="hr-side-key">LLM (Groq)</span><span class="hr-side-val">{config.LLM_MODEL_NAME}</span></div>
      <div class="hr-side-row"><span class="hr-side-key">Vector DB</span><span class="hr-side-val">Qdrant Hybrid</span></div>
      <div class="hr-side-row"><span class="hr-side-key">Collection</span><span class="hr-side-val">{config.QDRANT_COLLECTION_NAME}</span></div>
      <div class="hr-side-row"><span class="hr-side-key">Reranker</span><span class="hr-side-val">Jina v2</span></div>
      <div class="hr-side-row"><span class="hr-side-key">Storage</span><span class="hr-side-val">Backblaze B2</span></div>
      <div class="hr-side-row"><span class="hr-side-key">Tracing</span><span class="hr-side-val">{tracing_text}</span></div>
    </div>
    """


EMPTY_PLACEHOLDER_HTML = """
<div class="hr-empty-hero">
  <div class="hr-hero-chip">Grounded in Official Company HR Policies</div>
  <h2 class="hr-hero-heading">Ask anything about HR policies</h2>
  <p class="hr-hero-sub">
    Get fast, cited answers on annual &amp; sick leave, remote work, probation,
    expenses, benefits, code of conduct, and offboarding. Pick a quick topic from
    the sidebar or type your question below.
  </p>
</div>
"""


def _gpu_decorator(fn):
    return spaces.GPU(duration=60)(fn) if spaces is not None else fn


@_gpu_decorator
def respond(
    message: str,
    history: list[dict | ChatMessage],
    thread_id: str,
) -> Iterator[tuple[str, list[dict | ChatMessage], str]]:
    """Stream responsive status feedback and final cited answer into Gradio Chatbot."""
    query = (message or "").strip()
    if not query:
        yield "", history, thread_id
        return

    updated = list(history or [])
    updated.append(ChatMessage(role="user", content=query))
    pending_msg = ChatMessage(
        role="assistant",
        content="Querying Qdrant Cloud (dense + BM25) and reranking top policy chunks with Jina...",
        metadata={"title": "Searching HR Policy Knowledge Base", "status": "pending"},
    )
    updated.append(pending_msg)
    yield "", updated, thread_id

    started = time.perf_counter()
    try:
        agent, cache = get_assistant()
        answer = ask(agent, cache, query, thread_id=thread_id)
        elapsed = time.perf_counter() - started
        updated[-1] = ChatMessage(
            role="assistant",
            content=f"Retrieved and reranked top {config.TOP_K_RESULTS} policy chunks in {elapsed:.1f}s.",
            metadata={"title": "Searched HR Policies", "status": "done", "duration": round(elapsed, 2)},
        )
        updated.append(ChatMessage(role="assistant", content=answer))
    except Exception as exc:
        updated[-1] = ChatMessage(
            role="assistant",
            content=f"Could not complete the request: `{exc}`",
            metadata={"title": "Request Error", "status": "done"},
        )

    yield "", updated, thread_id


def reset_conversation() -> tuple[list, str, str]:
    """Clear the chat history and start a fresh LangGraph checkpointer thread."""
    return [], _new_thread_id(), ""


def build_ui() -> tuple[gr.Blocks, gr.themes.Base]:
    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.indigo,
        secondary_hue=gr.themes.colors.violet,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
    ).set(
        body_background_fill="#080a10",
        body_background_fill_dark="#080a10",
        block_background_fill="transparent",
        block_background_fill_dark="transparent",
        block_border_width="0px",
    )

    with gr.Blocks(
        title="Northstar Orbit · HR Policy Assistant",
        fill_height=True,
        fill_width=True,
    ) as demo:
        thread_state = gr.State(value=_new_thread_id)

        with gr.Sidebar(open=True, width=300):
            new_chat_btn = gr.Button("+ New Conversation", elem_id="hr-new-chat-btn")
            gr.HTML(_sidebar_status_html())

            gr.HTML('<div class="hr-side-section">Quick Questions</div>')
            quick_buttons: list[tuple[gr.Button, str]] = []
            for label, prompt_text in QUICK_PROMPTS:
                btn = gr.Button(label, elem_classes=["hr-quick-btn"], size="sm")
                quick_buttons.append((btn, prompt_text))

            gr.HTML(
                """
                <div class="hr-side-section">Covered Scope</div>
                <div class="hr-side-card">
                  Annual &amp; sick leave, remote/hybrid work, onboarding &amp; probation,
                  health insurance, expenses, performance reviews, IT security,
                  code of conduct, and offboarding.
                </div>
                """
            )

        with gr.Column(elem_id="hr-main-shell", scale=1):
            gr.HTML(_topbar_html())

            chatbot = gr.Chatbot(
                elem_id="hr-chatbot",
                show_label=False,
                layout="bubble",
                buttons=["copy", "copy_all"],
                placeholder=EMPTY_PLACEHOLDER_HTML,
                height="66vh",
                autoscroll=True,
                scale=1,
            )

            with gr.Row(elem_id="hr-composer"):
                msg_input = gr.Textbox(
                    elem_id="hr-input",
                    placeholder="Ask about leave, remote work, probation, expenses, benefits...",
                    show_label=False,
                    container=False,
                    lines=1,
                    max_lines=4,
                    scale=10,
                    autofocus=True,
                )
                send_btn = gr.Button(
                    "Send",
                    elem_id="hr-send-btn",
                    variant="primary",
                    scale=0,
                )

        # Submit on Enter or Send click
        msg_input.submit(
            fn=respond,
            inputs=[msg_input, chatbot, thread_state],
            outputs=[msg_input, chatbot, thread_state],
        )
        send_btn.click(
            fn=respond,
            inputs=[msg_input, chatbot, thread_state],
            outputs=[msg_input, chatbot, thread_state],
        )

        # New conversation resets LangGraph thread_id + chat UI
        new_chat_btn.click(
            fn=reset_conversation,
            outputs=[chatbot, thread_state, msg_input],
        )

        # Quick-prompt buttons send immediately
        for btn, prompt_text in quick_buttons:
            btn.click(
                fn=lambda history, tid, q=prompt_text: (yield from respond(q, history, tid)),
                inputs=[chatbot, thread_state],
                outputs=[msg_input, chatbot, thread_state],
            )

    return demo, theme


def main() -> None:
    demo, theme = build_ui()
    port = int(os.getenv("PORT", "7860"))
    demo.queue(default_concurrency_limit=8).launch(
        server_name="0.0.0.0",
        server_port=port,
        theme=theme,
        css=CUSTOM_CSS,
        head=HEAD_HTML,
    )


if __name__ == "__main__":
    main()
