from datetime import datetime
import itertools
import json
import os
from pathlib import Path
import re
import uuid

import httpx
import streamlit as st
from google import genai
from google.genai import types

CHAT_HEIGHT = 480
SYSTEM_PROMPT = (
    "You are KiroAI, a friendly, concise and helpful assistant. "
    "Use Markdown for formatting and fenced code blocks for code."
)
AVATARS = {"user": "👤", "assistant": "✨"}
BASE_DIR = Path(__file__).resolve().parent
CSS_FILE = BASE_DIR / "styles.css"
HTML_FILE = BASE_DIR / "ui.html"
CHATS_FILE = BASE_DIR / "chats.json"

OPENAI_URL = "https://api.openai.com/v1"
ENV_KEY_NAMES = ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")
BLOCKED_PREFIXES = ("sk-ant-", "sk-or-", "gsk_", "xai-", "pplx-", "fw_", "tgp_v1_")
PROVIDER_LABELS = {"openai": "OpenAI", "gemini": "Gemini"}
EXCLUDED_MODEL_TERMS = (
    "embed",
    "whisper",
    "tts",
    "dall-e",
    "image",
    "audio",
    "video",
    "omni",
    "decision",
    "robotics",
    "computer-use",
    "nano-banana",
    "transcribe",
    "moderation",
    "realtime",
    "sora",
    "babbage",
    "davinci",
    "customtools",
    "dialog",
    "argon",
    "codex",
    "search",
    "deep-research",
    "chatgpt-4o-latest",
    "instruct",
    "ft:",
)
THEME_BLOCK_RE = re.compile(r'\[data-theme="([^"]+)"\]\s*\{([^}]*)\}', re.S)

class ApiCallError(RuntimeError):
    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


def load_theme_bundle(theme_name: str | None) -> tuple[list[str], str, str]:
    raw_css = CSS_FILE.read_text(encoding="utf-8")
    matches = list(THEME_BLOCK_RE.finditer(raw_css))
    if not matches:
        raise ValueError("No themes defined in styles.css")
    theme_names = [m.group(1) for m in matches]
    active = theme_name if theme_name in theme_names else theme_names[0]
    selected = next(m.group(2) for m in matches if m.group(1) == active)
    rest = THEME_BLOCK_RE.sub("", raw_css)
    lines = [line.strip() for line in rest.splitlines() if line.strip()]
    imports = [line for line in lines if line.startswith("@import ")]
    body = [line for line in lines if not line.startswith("@import ")]
    theme_vars = "".join(line.strip() for line in selected.splitlines())
    return theme_names, active, "<style>" + "".join(imports) + f":root{{{theme_vars}}}" + "".join(body) + "</style>"


def load_html(name: str) -> str:
    content = HTML_FILE.read_text(encoding="utf-8")
    match = re.search(rf'<template id="{re.escape(name)}">(.*?)</template>', content, re.S)
    if not match:
        raise ValueError(f"Missing template: {name}")
    return "".join(line.strip() for line in match.group(1).splitlines())


def load_chats() -> list[dict]:
    if not CHATS_FILE.exists():
        return []
    try:
        data = json.loads(CHATS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    valid = [
        c for c in data
        if isinstance(c, dict)
        and isinstance(c.get("id"), str)
        and isinstance(c.get("messages"), list)
    ]
    return sorted(valid, key=lambda c: c.get("updated_at", ""), reverse=True)


def save_chats(chats: list[dict]) -> None:
    tmp = CHATS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(chats, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, CHATS_FILE)


def chat_title(messages: list[dict]) -> str:
    for msg in messages:
        if msg.get("role") == "user" and msg.get("content"):
            text = " ".join(str(msg["content"]).split())
            return text[:34] + ("…" if len(text) > 34 else "")
    return "New chat"


def persist_active_chat() -> None:
    messages = st.session_state.messages
    if not messages:
        return
    cid = st.session_state.active_chat_id
    now = datetime.now().isoformat(timespec="seconds")
    chats = [c for c in load_chats() if c["id"] != cid]
    entry = {
        "id": cid,
        "title": chat_title(messages),
        "updated_at": now,
        "messages": [dict(m) for m in messages],
    }
    chats.insert(0, entry)
    save_chats(chats)
    st.session_state.chats = chats


def start_new_chat() -> None:
    st.session_state.active_chat_id = uuid.uuid4().hex
    st.session_state.messages = []


def open_chat(chat_id: str) -> None:
    chats = load_chats()
    st.session_state.chats = chats
    target = next((c for c in chats if c["id"] == chat_id), None)
    if target is not None:
        st.session_state.active_chat_id = target["id"]
        st.session_state.messages = [dict(m) for m in target["messages"]]


def delete_chat(chat_id: str) -> None:
    chats = [c for c in load_chats() if c["id"] != chat_id]
    save_chats(chats)
    st.session_state.chats = chats
    if st.session_state.active_chat_id == chat_id:
        start_new_chat()


def env_api_key() -> str:
    for name in ENV_KEY_NAMES:
        try:
            key = st.secrets.get(name)
        except Exception:
            key = None
        if key:
            return str(key).strip().strip('"').strip("'")
        env_val = os.getenv(name)
        if env_val and env_val.strip():
            return env_val.strip().strip('"').strip("'")
    return ""


def _extract_error(response: httpx.Response) -> str:
    try:
        data = response.json()
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if err:
            return str(err)
        if data.get("message"):
            return str(data["message"])
    except Exception:
        pass
    text = response.text.strip()
    return text[:300] if text else f"HTTP {response.status_code}"


def _gemini_error_status(exc: Exception) -> int:
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    match = re.search(r"\b(400|401|403|404|429|500|502|503|504)\b", str(exc))
    return int(match.group(1)) if match else 0


def _is_retryable_model_error(status: int, message: str) -> bool:
    low = message.lower()
    if any(
        x in low
        for x in (
            "api_key_invalid",
            "invalid api key",
            "incorrect api key",
            "api key not valid",
            "insufficient_quota",
            "exceeded your current quota",
        )
    ):
        return False
    if status == 401:
        return False
    if status in (404, 429, 500, 502, 503, 504):
        return True
    return any(
        x in low
        for x in (
            "not found",
            "is not supported",
            "only supported in",
            "not a chat model",
            "v1/responses",
            "unsupported model",
            "model_not_found",
            "does not exist",
            "does not have access",
            "do not have access",
            "high demand",
            "overloaded",
            "unavailable",
            "try again",
            "temporarily",
            "timeout",
            "timed out",
            "quota",
            "rate limit",
            "paid tier",
            "billing",
            "permission_denied",
        )
    )


def _friendly_error(provider: str, exc: Exception) -> str:
    msg = str(exc)
    low = msg.lower()
    label = PROVIDER_LABELS[provider]
    if "insufficient_quota" in low or "exceeded your current quota" in low:
        if provider == "openai":
            return "Your OpenAI API key has no active credits or quota. Add billing at platform.openai.com/settings/organization/billing."
        return "Your Gemini API key has exceeded its quota. Check your usage in Google AI Studio."
    if any(x in low for x in ("high demand", "overloaded", "unavailable")) or "503" in low:
        return f"{label} is temporarily busy (high demand). Please try again in a moment."
    if "timeout" in low or "timed out" in low:
        return f"{label} took too long to respond. Please try again."
    return msg


@st.cache_resource(show_spinner=False)
def get_gemini_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key, http_options={"timeout": 30_000})


def _list_gemini_models(api_key: str) -> tuple[bool, list[str], int, str]:
    try:
        client = get_gemini_client(api_key)
        models = []
        for item in client.models.list():
            actions = getattr(item, "supported_actions", None) or []
            name = (getattr(item, "name", "") or "").removeprefix("models/")
            if name and ("generateContent" in actions or not actions):
                models.append(name)
        return True, models, 200, ""
    except Exception as exc:
        msg = str(exc)
        status = _gemini_error_status(exc)
        if not status and "api_key_invalid" in msg.lower():
            status = 401
        return False, [], status, msg


def _list_openai_models(api_key: str) -> tuple[bool, list[str], int, str]:
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(f"{OPENAI_URL}/models", headers=headers)
    except httpx.HTTPError as exc:
        return False, [], 0, str(exc)
    if resp.status_code == 200:
        try:
            data = resp.json().get("data") or []
        except Exception:
            return False, [], resp.status_code, "Invalid response from OpenAI."
        models = [m["id"] for m in data if isinstance(m, dict) and m.get("id")]
        return True, models, 200, ""
    return False, [], resp.status_code, _extract_error(resp)


@st.cache_data(show_spinner=False, ttl=300)
def resolve_provider(api_key: str) -> tuple[str, list[str]]:
    if api_key.startswith(BLOCKED_PREFIXES):
        raise RuntimeError("Only OpenAI and Gemini API keys are allowed.")
    if api_key.startswith("AIza"):
        candidates = ["gemini"]
    elif api_key.startswith("sk-"):
        candidates = ["openai"]
    else:
        candidates = ["gemini", "openai"]

    last_error = ""
    for provider in candidates:
        if provider == "gemini":
            ok, models, status, err = _list_gemini_models(api_key)
        else:
            ok, models, status, err = _list_openai_models(api_key)
        ranked = rank_models(provider, models)
        if ok and ranked:
            return provider, ranked
        last_error = err or f"No chat model available on {PROVIDER_LABELS[provider]}."
        if len(candidates) == 1 and status in (400, 401, 403):
            raise RuntimeError(f"{PROVIDER_LABELS[provider]} rejected the API key: {last_error}")
    raise RuntimeError(f"Only OpenAI and Gemini API keys are allowed. ({last_error})")


def _gemini_rank(name: str) -> tuple:
    match = re.search(r"gemini-(\d+)(?:\.(\d+))?", name)
    major = int(match.group(1)) if match else 0
    minor = int(match.group(2)) if match and match.group(2) else 0
    is_preview = any(x in name for x in ("preview", "latest", "alpha", "beta"))
    is_fast = any(x in name for x in ("hydrogen", "flash")) and "lite" not in name
    return (is_preview, not is_fast, -major, -minor, name)


def _openai_rank(name: str) -> tuple:
    is_snapshot = bool(re.search(r"-\d{4}-\d{2}-\d{2}$", name))
    is_preview = any(x in name for x in ("preview", "latest", "alpha", "beta", "exp"))
    is_gpt = name.startswith("gpt-")
    is_mini = "mini" in name and "nano" not in name
    is_chat = not any(x in name for x in ("pro", "nano"))
    match = re.search(r"gpt-(\d+)(?:\.(\d+))?", name)
    major = int(match.group(1)) if match else 0
    minor = int(match.group(2)) if match and match.group(2) else 0
    return (not is_gpt, not is_chat, is_preview, is_snapshot, not is_mini, -major, -minor, name)


def rank_models(provider: str, models: list[str]) -> list[str]:
    filtered = [
        name for name in models
        if not any(term in name.lower() for term in EXCLUDED_MODEL_TERMS)
    ]
    if provider == "gemini":
        gemini_models = [
            m for m in filtered
            if m.startswith("gemini-") and not re.match(r"^gemini-(1\.|2\.)", m)
        ]
        return sorted(dict.fromkeys(gemini_models), key=_gemini_rank)
    if provider == "openai":
        openai_models = [
            m for m in filtered
            if not re.search(r"-(0314|0613|0125|1106)$", m)
        ]
        return sorted(dict.fromkeys(openai_models), key=_openai_rank)
    return []


def _stream_gemini(api_key: str, model: str, messages: list):
    client = get_gemini_client(api_key)
    contents = [
        {"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]}
        for m in messages
        if m.get("content")
    ]
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
    )
    yielded = False
    try:
        for chunk in client.models.generate_content_stream(model=model, contents=contents, config=config):
            if chunk.text:
                yielded = True
                yield chunk.text
    except Exception as exc:
        if not yielded and "thinking" in str(exc).lower():
            fallback_config = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT)
            try:
                for chunk in client.models.generate_content_stream(
                    model=model, contents=contents, config=fallback_config
                ):
                    if chunk.text:
                        yield chunk.text
                return
            except Exception as exc2:
                raise ApiCallError(str(exc2), _gemini_error_status(exc2)) from exc2
        raise ApiCallError(str(exc), _gemini_error_status(exc)) from exc


def _stream_openai(api_key: str, model: str, messages: list, system_role: str = "system"):
    chat_messages = [{"role": system_role, "content": SYSTEM_PROMPT}]
    chat_messages.extend(
        {"role": "user" if m["role"] == "user" else "assistant", "content": m["content"]}
        for m in messages
        if m.get("content")
    )
    payload = {
        "model": model,
        "messages": chat_messages,
        "stream": True,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "content-type": "application/json",
    }
    timeout = httpx.Timeout(30.0, connect=10.0)
    try:
        with httpx.Client(timeout=timeout) as client:
            with client.stream("POST", f"{OPENAI_URL}/chat/completions", headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    resp.read()
                    err_msg = _extract_error(resp)
                    if (
                        resp.status_code == 400
                        and system_role == "system"
                        and "system" in err_msg.lower()
                        and "not support" in err_msg.lower()
                    ):
                        yield from _stream_openai(api_key, model, messages, system_role="developer")
                        return
                    raise ApiCallError(err_msg, resp.status_code)
                ctype = resp.headers.get("content-type", "")
                if "text/event-stream" not in ctype:
                    resp.read()
                    data = resp.json()
                    text = (((data.get("choices") or [{}])[0]).get("message") or {}).get("content")
                    if text:
                        yield text
                    return
                for line in resp.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    event = json.loads(raw)
                    if event.get("error"):
                        err = event["error"]
                        msg = str(err.get("message") if isinstance(err, dict) else err)
                        raise ApiCallError(msg, resp.status_code)
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    content = (choices[0].get("delta") or {}).get("content")
                    if content:
                        yield content
    except httpx.HTTPError as exc:
        raise ApiCallError(str(exc), 0) from exc


def open_stream(provider: str, api_key: str, models: list[str], messages: list):
    last_error = None
    for model in models[:6]:
        gen = _stream_gemini(api_key, model, messages) if provider == "gemini" else _stream_openai(api_key, model, messages)
        try:
            first_chunk = next(gen, None)
            return first_chunk, gen
        except ApiCallError as exc:
            last_error = exc
            if not _is_retryable_model_error(exc.status, str(exc)):
                raise RuntimeError(f"{PROVIDER_LABELS[provider]} error: {_friendly_error(provider, exc)}") from exc
    raise RuntimeError(f"{PROVIDER_LABELS[provider]} error: {_friendly_error(provider, last_error)}")


st.set_page_config(page_title="KiroAI Chatbot", page_icon="✨", layout="centered")
st.session_state.setdefault("chats", load_chats())
st.session_state.setdefault("active_chat_id", uuid.uuid4().hex)
st.session_state.setdefault("messages", [])
theme_names, active_theme, page_css = load_theme_bundle(st.session_state.get("theme"))
st.session_state["theme"] = active_theme
st.session_state.setdefault("saved_api_key", "")
st.session_state.setdefault("detected_provider", "")
st.session_state.setdefault("settings_error", "")

st.markdown(page_css + load_html("footer"), unsafe_allow_html=True)

history_slot = st.container()

_, right = st.columns([5, 2])
with right:
    with st.popover("⚙️ Settings"):
        st.selectbox("Theme", theme_names, key="theme")
        with st.form("settings_form", border=False):
            key_input = st.text_input(
                "API key (OpenAI or Gemini)",
                key="api_key_input",
                type="password",
                placeholder="Paste OpenAI or Gemini API key",
            )
            submitted = st.form_submit_button("Save", width="stretch")
        if submitted:
            candidate_key = key_input.strip().strip('"').strip("'")
            st.session_state.settings_error = ""
            if not candidate_key:
                st.session_state.saved_api_key = ""
                st.session_state.detected_provider = ""
                resolve_provider.clear()
                st.toast("API key cleared.", icon="ℹ️")
            else:
                try:
                    with st.spinner("Detecting API key…"):
                        resolve_provider.clear()
                        provider, _ = resolve_provider(candidate_key)
                    st.session_state.saved_api_key = candidate_key
                    st.session_state.detected_provider = PROVIDER_LABELS[provider]
                    st.toast(f"Connected: {PROVIDER_LABELS[provider]}", icon="✅")
                except Exception as exc:
                    st.session_state.saved_api_key = ""
                    st.session_state.detected_provider = ""
                    st.session_state.settings_error = str(exc)
                    st.toast("Could not connect API key.", icon="⚠️")
        if st.session_state.settings_error:
            st.error(st.session_state.settings_error)
        elif st.session_state.detected_provider:
            st.success(f"Connected: {st.session_state.detected_provider}")
        else:
            st.caption("No API key set")
        st.button(
            "🗑️ Clear chat",
            on_click=delete_chat,
            args=(st.session_state.active_chat_id,),
            key="clear_chat_btn",
        )

api_key = st.session_state.saved_api_key or env_api_key()

chat_box = st.container(height=CHAT_HEIGHT, border=True, key="chat_box")

prompt = st.chat_input("Message KiroAI…")
if prompt:
    prompt = prompt.strip() or None
missing_key = bool(prompt and not api_key)
if missing_key:
    prompt = None
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})

with chat_box:
    if not st.session_state.messages:
        st.markdown(load_html("welcome"), unsafe_allow_html=True)

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
            st.markdown(msg["content"])

    if missing_key:
        st.warning("Add an OpenAI or Gemini API key in ⚙️ Settings and click Save.", icon="🔑")

    if prompt:
        with st.chat_message("assistant", avatar=AVATARS["assistant"]):
            try:
                with st.spinner("Thinking…"):
                    provider, models = resolve_provider(api_key)
                    first_chunk, stream = open_stream(
                        provider,
                        api_key,
                        models,
                        st.session_state.messages,
                    )
                    st.session_state.detected_provider = PROVIDER_LABELS[provider]
                reply = st.write_stream(itertools.chain([first_chunk], stream)) if first_chunk is not None else ""
                if isinstance(reply, str) and reply.strip():
                    st.session_state.messages.append({"role": "assistant", "content": reply})
                    persist_active_chat()
                else:
                    st.warning("No response received.")
                    st.session_state.messages.pop()
            except Exception as exc:
                st.error(f"Couldn't get a response: {exc}")
                if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
                    st.session_state.messages.pop()

with history_slot:
    with st.popover("✦ KiroAI", key="history_menu"):
        st.button("➕ New conversation", width="stretch", on_click=start_new_chat, key="new_chat_btn")
        st.divider()
        st.caption("Chat history")
        if not st.session_state.chats:
            st.caption("No past chats yet.")
        for item in st.session_state.chats:
            cid = item["id"]
            is_active = cid == st.session_state.active_chat_id
            col_open, col_del = st.columns([5, 1], vertical_alignment="center")
            with col_open:
                st.button(
                    item.get("title") or "Untitled chat",
                    key=f"chat_open_{cid}",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                    on_click=open_chat,
                    args=(cid,),
                )
            with col_del:
                st.button(
                    "🗑️",
                    key=f"chat_del_{cid}",
                    on_click=delete_chat,
                    args=(cid,),
                )
