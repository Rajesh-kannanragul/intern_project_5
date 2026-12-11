"""margin - a research assistant for your own documents.

    pip install "streamlit>=1.40" groq pypdf python-docx numpy pandas
    pip install sentence-transformers      # optional, better search
    streamlit run app.py
"""

import hashlib
import html
import inspect
import io
import math
import os
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from string import Template

import numpy as np
import streamlit as st

try:
    from groq import Groq
except Exception:
    Groq = None

try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

try:
    import docx
    _ = docx.Document  # the old "docx" package on PyPI doesn't have this
except Exception:
    docx = None


ACCENT, AMBER, INK, MUTED = "#2f6f5e", "#b7791f", "#1c2420", "#6b746f"
LINE, PANEL, NIGHT = "#e3e8e5", "#f3f6f4", "#13231e"

MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant",
          "openai/gpt-oss-120b", "openai/gpt-oss-20b"]
FAST_MODEL = "llama-3.1-8b-instant"   # used for follow-up suggestions
LANGS = ["English", "Tamil", "Hindi", "Arabic", "French", "Spanish", "Same as question"]
STYLES = {
    "Balanced": "Answer clearly in a few short paragraphs.",
    "Concise": "Keep the answer under 120 words.",
    "Detailed": "Give a thorough, well-structured answer with headings where useful.",
    "Bullet points": "Answer as a tight bulleted list.",
}
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"

# Streamlit reads its theme only at startup, from .streamlit/config.toml in the
# folder it's launched from. Write it on first run; one restart applies it.
cfg = Path.cwd() / ".streamlit" / "config.toml"
theme_written = False
try:
    current = cfg.read_text() if cfg.exists() else ""
    if "[theme]" not in current:
        cfg.parent.mkdir(exist_ok=True)
        cfg.write_text(current + f'\n[theme]\nbase = "light"\nprimaryColor = "{ACCENT}"\n'
                       f'backgroundColor = "#ffffff"\nsecondaryBackgroundColor = "{PANEL}"\n'
                       f'textColor = "{INK}"\n')
        theme_written = True
except OSError:
    pass

st.set_page_config(page_title="margin", layout="wide")

# streamlit renamed use_container_width -> width="stretch" in 1.46
WIDE = ({"width": "stretch"} if "width" in inspect.signature(st.button).parameters
        else {"use_container_width": True})

CSS = Template("""<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, .stApp, .stApp p, .stApp label, .stApp input, .stApp textarea, .stApp button, .stApp li {
  font-family: Inter, system-ui, -apple-system, 'Segoe UI', sans-serif; }
.block-container { padding-top: 3.4rem; padding-bottom: 2.5rem; max-width: 1260px; }
[data-testid="stAppDeployButton"], [data-testid="stDeployButton"], footer { display: none !important; }
[data-testid="stSidebar"] { border-right: 1px solid $line; }

/* hero band */
.hero { background: $night; color: #eef1ec; border-radius: 16px; padding: 30px 34px 26px;
  display: flex; justify-content: space-between; align-items: flex-end; gap: 24px; flex-wrap: wrap;
  margin-bottom: 18px; position: relative; overflow: hidden; }
.hero::after { content: ""; position: absolute; left: 34px; right: 34px; bottom: 0; height: 2px;
  background: linear-gradient(90deg, $amber 0 18%, transparent 18%); }
.hero .brand { font-family: Fraunces, Georgia, serif; font-size: 40px; font-weight: 600;
  letter-spacing: -1px; line-height: 1; }
.hero .tag { color: #a9b8b1; margin-top: 10px; font-size: 15px; max-width: 46ch; }
.hero .stats { display: flex; gap: 28px; flex-wrap: wrap; }
.hero .stat b { display: block; font: 500 22px/1.1 Fraunces, Georgia, serif; color: #fff; }
.hero .stat span { font: 11px 'JetBrains Mono', monospace; color: #8fa198; text-transform: uppercase;
  letter-spacing: .08em; }
.hero .live { color: #7fd1b4; } .hero .off { color: #e8b660; }

/* cards */
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 12px !important; border-color: $line !important;
  box-shadow: 0 1px 2px rgba(19,35,30,.04), 0 6px 20px rgba(19,35,30,.04); }
.eyebrow { font: 500 11px 'JetBrains Mono', monospace; color: $muted; text-transform: uppercase;
  letter-spacing: .1em; margin-bottom: 6px; }
.h2 { font-family: Fraunces, Georgia, serif; font-size: 24px; font-weight: 600; margin: 4px 0 4px; }
.sub { color: $muted; font-size: 14.5px; margin-bottom: 16px; }

/* chat */
[data-testid="stChatMessage"] { background: transparent; padding: .85rem 0; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: $panel; padding: .85rem 1.1rem; border-radius: 12px; }
[data-testid="stChatMessage"] .stMarkdown p, [data-testid="stChatMessage"] .stMarkdown li {
  font-family: Charter, 'Iowan Old Style', Georgia, serif; font-size: 16.5px; line-height: 1.65; max-width: 72ch; }
.stamp { font: 11.5px 'JetBrains Mono', monospace; color: $muted; margin-top: 2px; }
.followup-h { font: 500 11px 'JetBrains Mono', monospace; color: $muted; text-transform: uppercase;
  letter-spacing: .08em; margin: 14px 0 2px; }

/* sources */
.note { border-left: 2px solid $amber; background: #fbf7ef; padding: 11px 13px;
  border-radius: 0 8px 8px 0; margin-bottom: 12px; }
.note .h { font: 11.5px 'JetBrains Mono', monospace; color: $muted; margin-bottom: 6px; }
.note .h b { color: $amber; }
.note p { font-family: Charter, Georgia, serif; font-size: 14px; line-height: 1.55; margin: 0; color: $ink; }

/* library cards */
.doc-name { font-weight: 600; font-size: 15px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.doc-meta { font: 11.5px 'JetBrains Mono', monospace; color: $muted; margin: 4px 0 10px; }
.doc-kind { display: inline-block; font: 600 10.5px 'JetBrains Mono', monospace; color: $accent;
  background: rgba(47,111,94,.1); border-radius: 4px; padding: 2px 6px; margin-right: 8px; }

[data-testid="stMetricValue"] { font-family: Fraunces, Georgia, serif; }
[data-testid="stMain"] .stButton button[kind="tertiary"] { color: $accent; min-height: 0; padding: 2px 0; }
[data-testid="stMain"] .stButton button[kind="tertiary"]:hover { text-decoration: underline; }
[data-testid="stMain"] .stButton:has(button[kind="tertiary"]) { margin-bottom: -10px; }
.side-h { font: 500 11px 'JetBrains Mono', monospace; color: $muted; text-transform: uppercase;
  letter-spacing: .1em; margin: 20px 0 8px; }
</style>""").substitute(accent=ACCENT, amber=AMBER, ink=INK, muted=MUTED, line=LINE, panel=PANEL, night=NIGHT)
st.markdown(CSS, unsafe_allow_html=True)

ss = st.session_state
for key, val in {"messages": [], "docs": {}, "index": None, "seen": set(), "selected": None,
                 "queued": None, "page": "Chat"}.items():
    ss.setdefault(key, val)


def side_label(text):
    st.markdown(f'<div class="side-h">{text}</div>', unsafe_allow_html=True)


def section(eyebrow, title, sub=""):
    st.markdown(f'<div class="eyebrow">{eyebrow}</div><div class="h2">{title}</div>'
                + (f'<div class="sub">{sub}</div>' if sub else ""), unsafe_allow_html=True)


# ---- reading files ---------------------------------------------------------

def read_file(f):
    """Returns a list of (page_number, text)."""
    data, ext = f.getvalue(), f.name.rsplit(".", 1)[-1].lower()
    if ext == "pdf":
        if not PdfReader:
            raise RuntimeError("pip install pypdf")
        return [(i + 1, p.extract_text() or "") for i, p in enumerate(PdfReader(io.BytesIO(data)).pages)]
    if ext == "docx":
        if not docx:
            raise RuntimeError("pip install python-docx")
        d = docx.Document(io.BytesIO(data))
        lines = [p.text for p in d.paragraphs]
        lines += [" | ".join(c.text for c in row.cells) for t in d.tables for row in t.rows]
        return [(1, "\n".join(lines))]
    return [(1, data.decode("utf-8", errors="ignore"))]


def add_files(files):
    for f in files or []:
        fid = hashlib.md5(f.getvalue()).hexdigest()[:10]
        if fid in ss.seen:
            continue
        ss.seen.add(fid)
        try:
            pages = read_file(f)
        except Exception as e:
            st.warning(f"Couldn't read {f.name}: {e}")
            continue
        text = "\n".join(t for _, t in pages)
        if not text.strip():
            st.warning(f"{f.name} has no readable text (scanned PDF?)")
            continue
        ss.docs[fid] = {"name": f.name, "pages": pages, "chunks": 0, "words": len(text.split()),
                        "kind": f.name.rsplit(".", 1)[-1].upper(), "added": datetime.now().strftime("%d %b, %H:%M"),
                        "summary": None}


def split(text, size, overlap):
    # split into sentences, then pack them into chunks of about `size` chars
    text = re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", text)).strip()
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n\n", text) if p.strip()]
    overlap = min(overlap, size // 2)
    out, cur = [], ""
    for p in parts:
        if len(cur) + len(p) < size:
            cur = f"{cur} {p}".strip()
            continue
        if cur:
            out.append(cur)
        if len(p) > size:  # tables, code etc. with no sentence breaks
            out += [p[i:i + size] for i in range(0, len(p), size - overlap)]
            cur = ""
        else:
            cur = f"{cur[-overlap:] if overlap else ''} {p}".strip()
    if cur:
        out.append(cur)
    return out


# ---- search ----------------------------------------------------------------

STOPWORDS = set("a an the of to in and or is are was were be for on with as by at it this that from".split())


def words(text):
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        toks = [words(t) for t in texts]
        self.tf = [Counter(t) for t in toks]
        self.len = np.array([len(t) for t in toks], float)
        self.k1, self.b = k1, b
        n = len(toks)
        df = Counter(w for t in toks for w in set(t))
        self.idf = {w: math.log(1 + (n - c + .5) / (c + .5)) for w, c in df.items()}

    def score(self, query):
        q = set(words(query))
        norm = self.k1 * (1 - self.b + self.b * self.len / max(self.len.mean(), 1))
        out = np.zeros(len(self.tf))
        for i, tf in enumerate(self.tf):
            out[i] = sum(self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + norm[i]) for w in q if w in tf)
        return out


@st.cache_resource(show_spinner=False)
def embedder():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(EMBEDDER)
    except Exception:
        return None


def build_index(size, overlap, dense):
    chunks = []
    for fid, d in ss.docs.items():
        n = 0
        for page, text in d["pages"]:
            for c in split(text, size, overlap):
                chunks.append({"fid": fid, "doc": d["name"], "page": page, "text": c})
                n += 1
        d["chunks"] = n
    model = embedder() if dense and chunks else None
    vecs = model.encode([c["text"] for c in chunks], normalize_embeddings=True) if model else None
    ss.index = {"chunks": chunks, "bm25": BM25([c["text"] for c in chunks]),
                "vecs": vecs, "key": (size, overlap, dense, tuple(ss.docs))}


def search(query, k, method, only=None):
    ix = ss.index
    if not ix or not ix["chunks"] or not query.strip():
        return []
    scores = []
    if method != "Semantic" or ix["vecs"] is None:
        scores.append(ix["bm25"].score(query))
    if method != "Keyword" and ix["vecs"] is not None:
        scores.append(ix["vecs"] @ embedder().encode([query], normalize_embeddings=True)[0])
    # reciprocal rank fusion, so bm25 and cosine scores don't need normalising
    fused = np.zeros(len(ix["chunks"]))
    for s in scores:
        fused[np.argsort(-s)] += 1 / (61 + np.arange(len(s)))
    if only:
        fused[[c["fid"] not in only for c in ix["chunks"]]] = -1
    top = [i for i in np.argsort(-fused)[:k] if fused[i] > 0]
    return [{**ix["chunks"][i], "match": float(fused[i] * 61 / len(scores))} for i in top]


# ---- model -----------------------------------------------------------------

def lang_rule(lang):
    return ("Reply in the language the question is written in." if lang == "Same as question"
            else f"Always reply in {lang}.")


def make_prompt(question, sources, lang, style):
    rule = f"{lang_rule(lang)} {STYLES[style]}"
    if sources:
        rule += (" Answer from the numbered excerpts and cite them inline like [1] or [2]. "
                 "If they don't cover the question, say that first.")
    msgs = [{"role": "system", "content": "You are a careful, plain-spoken research assistant. " + rule}]
    msgs += [{"role": m["role"], "content": m["content"]} for m in ss.messages[-12:]]
    if sources:
        ctx = "\n\n".join(f"[{i}] {s['doc']}, p.{s['page']}\n{s['text']}" for i, s in enumerate(sources, 1))
        question = f"Excerpts:\n{ctx}\n\nQuestion: {question}"
    msgs.append({"role": "user", "content": question})
    return msgs


def stream(client, model, msgs, temp, max_tokens, info):
    for chunk in client.chat.completions.create(model=model, messages=msgs, temperature=temp,
                                                max_tokens=max_tokens, stream=True):
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
        usage = getattr(getattr(chunk, "x_groq", None), "usage", None)
        if usage:
            info["tokens"] = getattr(usage, "total_tokens", None)


def follow_ups(client, question, answer, lang):
    try:
        r = client.chat.completions.create(
            model=FAST_MODEL, temperature=0.5, max_tokens=160,
            messages=[{"role": "system", "content": "Suggest three short follow-up questions the user might "
                       f"ask next. One per line. No numbering, no extra text. {lang_rule(lang)}"},
                      {"role": "user", "content": f"Question: {question}\n\nAnswer: {answer[:2500]}"}])
        lines = [l.strip(" -*•\t0123456789.)") for l in r.choices[0].message.content.splitlines()]
        return [l for l in lines if len(l) > 8][:3]
    except Exception:
        return []


def summarise(client, model, doc, lang):
    text = "\n".join(t for _, t in doc["pages"])[:14000]
    r = client.chat.completions.create(
        model=model, temperature=0.2, max_tokens=450,
        messages=[{"role": "system", "content": "Summarise the document in 4 to 6 bullet points, then add one "
                   f"line starting 'Useful for:'. {lang_rule(lang)}"},
                  {"role": "user", "content": text}])
    return r.choices[0].message.content


def note(n, s, limit=480):
    text = s["text"] if len(s["text"]) <= limit else s["text"][:limit].rsplit(" ", 1)[0] + " ..."
    st.markdown(f'<div class="note"><div class="h"><b>[{n}]</b> {html.escape(s["doc"])}, p.{s["page"]}'
                f' · {min(s["match"], 1):.0%}</div><p>{html.escape(text)}</p></div>', unsafe_allow_html=True)


# ---- sidebar ---------------------------------------------------------------

with st.sidebar:
    side_label("Connection")
    env_key = os.getenv("GROQ_API_KEY", "")
    if not env_key:
        try:
            env_key = st.secrets.get("GROQ_API_KEY", "")
        except Exception:
            pass
    api_key = env_key or st.text_input("Groq API key", type="password", placeholder="gsk_...")
    if env_key:
        st.caption("Key loaded from environment.")

    side_label("Model")
    model = st.selectbox("Model", MODELS)
    lang = st.selectbox("Answer in", LANGS)
    temp = st.slider("Creativity", 0.0, 1.0, 0.2, 0.05, help="Lower is more factual.")
    max_tokens = st.slider("Max answer length", 256, 4096, 1024, 128)

    side_label("Retrieval")
    use_docs = st.toggle("Ground answers in my files", True)
    method = st.radio("Search method", ["Hybrid", "Keyword", "Semantic"], horizontal=True)
    top_k = st.slider("Passages per answer", 1, 10, 4)
    with st.expander("Chunking"):
        size = st.slider("Chunk size (characters)", 300, 2000, 900, 100)
        overlap = st.slider("Overlap (characters)", 0, 400, 120, 20)

    if ss.messages:
        side_label("Conversation")
        log = "\n\n".join(f"**{'You' if m['role'] == 'user' else 'margin'}:** {m['content']}" for m in ss.messages)
        c1, c2 = st.columns(2)
        c1.download_button("Export", log, "conversation.md", **WIDE)
        if c2.button("Clear", **WIDE):
            ss.messages, ss.selected = [], None
            st.rerun()


# keep the index in sync with files and settings
dense = method != "Keyword"
if not ss.docs:
    ss.index = None
elif not ss.index or ss.index["key"] != (size, overlap, dense, tuple(ss.docs)):
    with st.spinner("Indexing files..."):
        build_index(size, overlap, dense)
ix = ss.index
semantic_on = bool(ix and ix["vecs"] is not None)
client = Groq(api_key=api_key) if (Groq and api_key) else None


# ---- hero + navigation -----------------------------------------------------

answers = [m for m in ss.messages if m["role"] == "assistant"]
state = ('<b class="live">Live</b>' if client else '<b class="off">Offline</b>')
st.markdown(f"""<div class="hero">
  <div><div class="brand">margin</div>
       <div class="tag">Ask your documents anything. Every answer shows the passages it came from.</div></div>
  <div class="stats">
    <div class="stat"><b>{len(ss.docs)}</b><span>files</span></div>
    <div class="stat"><b>{len(ix["chunks"]) if ix else 0}</b><span>passages</span></div>
    <div class="stat"><b>{len(answers)}</b><span>answers</span></div>
    <div class="stat">{state}<span>{html.escape(model.split("/")[-1])}</span></div>
  </div></div>""", unsafe_allow_html=True)

if theme_written:
    st.info("Theme saved to .streamlit/config.toml. Stop the app (Ctrl+C) and start it again once to apply it.")
if not Groq:
    st.warning("The groq package isn't installed. Run: pip install groq")
elif not api_key:
    st.warning("Add your Groq API key in the sidebar to start asking questions.")

page = st.segmented_control("Section", ["Chat", "Library", "Insights"], key="page",
                            label_visibility="collapsed") or "Chat"
st.write("")


# ---- chat ------------------------------------------------------------------

def ask(question, only, style):
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        if not client:
            st.error("Add your Groq API key in the sidebar first.")
            st.stop()
        sources = search(question, top_k, method, only) if use_docs else []
        info, t0 = {}, time.time()
        try:
            answer = st.write_stream(stream(client, model, make_prompt(question, sources, lang, style),
                                            temp, max_tokens, info))
        except Exception as e:
            st.error(f"Request failed: {e}")
            st.stop()
        latency = time.time() - t0
        with st.spinner("Thinking of follow-ups..."):
            nexts = follow_ups(client, question, str(answer), lang)
    stamp = f"{model.split('/')[-1]} · {latency:.1f}s" + (f" · {info['tokens']} tokens" if info.get("tokens") else "")
    ss.messages.append({"role": "user", "content": question})
    ss.messages.append({"role": "assistant", "content": answer if isinstance(answer, str) else str(answer),
                        "sources": sources, "stamp": stamp, "latency": latency,
                        "tokens": info.get("tokens") or 0, "next": nexts})
    if sources:
        ss.selected = len(ss.messages) - 1
    st.rerun()


if page == "Chat":
    has_rail = bool(ss.docs) or any(m.get("sources") for m in ss.messages)
    left, right = st.columns([1.75, 1], gap="large") if has_rail else (st.container(), None)

    with left:
        c1, c2 = st.columns(2)
        names = {fid: d["name"] for fid, d in ss.docs.items()}
        only = c1.multiselect("Search in", list(names), format_func=names.get,
                              placeholder="All files" if names else "No files yet", disabled=not names)
        style = c2.selectbox("Answer style", list(STYLES))

        if not ss.messages:
            with st.container(border=True):
                section("Start here", "What would you like to know?",
                        "Ask about your files, or anything at all. Grounded answers cite their sources.")
                examples = (["Summarise these files in five points", "What dates and deadlines are mentioned?",
                             "What are the main risks or open questions?"] if ss.docs else
                            ["How does retrieval-augmented generation work?",
                             "What makes a good chunk size for search?"])
                for ex in examples:
                    if st.button(f"→ {ex}", type="tertiary", key="ex" + ex):
                        ss.queued = ex
                        st.rerun()

        last = len(ss.messages) - 1
        for i, m in enumerate(ss.messages):
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m["role"] != "assistant":
                    continue
                st.markdown(f'<div class="stamp">{html.escape(m["stamp"])}</div>', unsafe_allow_html=True)
                a, b, c = st.columns([1.2, 1.2, 3])
                with a:
                    st.feedback("thumbs", key=f"fb{i}")
                if m["sources"] and ss.selected != i and b.button(f"{len(m['sources'])} sources",
                                                                 key=f"src{i}", type="tertiary"):
                    ss.selected = i
                    st.rerun()
                if i == last and c.button("Regenerate", key="regen", type="tertiary"):
                    ss.queued = ss.messages[i - 1]["content"]
                    ss.messages = ss.messages[:i - 1]
                    st.rerun()
                if i == last and m.get("next"):
                    st.markdown('<div class="followup-h">Ask next</div>', unsafe_allow_html=True)
                    for j, q in enumerate(m["next"]):
                        if st.button(f"→ {q}", type="tertiary", key=f"nx{i}-{j}"):
                            ss.queued = q
                            st.rerun()

        question = st.chat_input("Ask a question") or ss.queued
        ss.queued = None
        if question:
            ask(question, set(only), style)

    if right is not None:
        with right:
            sel = ss.selected
            if sel is not None and sel < len(ss.messages) and ss.messages[sel].get("sources"):
                n_answer = sum(m["role"] == "assistant" for m in ss.messages[:sel + 1])
                section("Sources", f"Answer {n_answer}")
                for n, s in enumerate(ss.messages[sel]["sources"], 1):
                    note(n, s)
            else:
                section("Sources", "Passages", "The passages behind each answer appear here.")
                q = st.text_input("Search your files", placeholder="Try a quick search...",
                                  label_visibility="collapsed")
                for n, s in enumerate(search(q, top_k, method), 1):
                    note(n, s, 300)
                if dense and not semantic_on:
                    st.caption("Semantic search is off. Install sentence-transformers to turn it on.")


# ---- library ---------------------------------------------------------------

elif page == "Library":
    section("Library", "Your documents", "PDF, Word, text, Markdown, CSV and JSON. Files stay in this session only.")
    with st.container(border=True):
        add_files(st.file_uploader("Add files", type=["pdf", "docx", "txt", "md", "csv", "json"],
                                   accept_multiple_files=True, label_visibility="collapsed"))
    if ss.docs and (not ss.index or ss.index["key"][3] != tuple(ss.docs)):
        st.rerun()  # new files arrived, rebuild the index at the top of the script

    if not ss.docs:
        st.caption("No files yet. Upload a few above and they'll appear here as cards.")
    cols = st.columns(3)
    for n, (fid, d) in enumerate(list(ss.docs.items())):
        with cols[n % 3].container(border=True):
            st.markdown(f'<div class="doc-name" title="{html.escape(d["name"])}">{html.escape(d["name"])}</div>'
                        f'<div class="doc-meta"><span class="doc-kind">{d["kind"]}</span>{len(d["pages"])} pages · '
                        f'{d["words"]:,} words · {d["chunks"]} chunks</div>', unsafe_allow_html=True)
            if d["summary"]:
                st.markdown(d["summary"])
            with st.expander("Preview"):
                st.caption(d["pages"][0][1][:700] + ("..." if len(d["pages"][0][1]) > 700 else ""))
            a, b = st.columns(2)
            if a.button("Summarise" if not d["summary"] else "Refresh summary", key="sum" + fid,
                        disabled=not client, **WIDE):
                with st.spinner("Summarising..."):
                    try:
                        d["summary"] = summarise(client, model, d, lang)
                    except Exception as e:
                        st.error(f"Couldn't summarise: {e}")
                st.rerun()
            if b.button("Remove", key="rm" + fid, **WIDE):
                del ss.docs[fid]
                st.rerun()


# ---- insights --------------------------------------------------------------

else:
    section("Insights", "This session", "How the assistant has been performing while you work.")
    lat = [m["latency"] for m in answers]
    grounded = sum(bool(m["sources"]) for m in answers)
    votes = [ss.get(f"fb{i}") for i, m in enumerate(ss.messages) if m["role"] == "assistant"]
    rated = [v for v in votes if v is not None]
    k1, k2, k3, k4 = st.columns(4)
    for col, lbl, val in [(k1, "Questions", len(answers)),
                          (k2, "Avg. response", f"{np.mean(lat):.1f}s" if lat else "–"),
                          (k3, "Grounded answers", f"{grounded / len(answers):.0%}" if answers else "–"),
                          (k4, "Rated helpful", f"{sum(rated) / len(rated):.0%}" if rated else "–")]:
        with col.container(border=True):
            st.metric(lbl, val)

    if not answers:
        st.caption("Ask a few questions in Chat and the charts will fill in here.")
    else:
        a, b = st.columns([1.4, 1], gap="large")
        with a.container(border=True):
            st.markdown('<div class="eyebrow">Response time per answer (seconds)</div>', unsafe_allow_html=True)
            st.bar_chart({"seconds": [round(x, 2) for x in lat]}, color=ACCENT, height=240)
        with b.container(border=True):
            st.markdown('<div class="eyebrow">Most cited files</div>', unsafe_allow_html=True)
            cited = Counter(s["doc"] for m in answers for s in m["sources"])
            if cited:
                st.dataframe([{"File": k, "Citations": v} for k, v in cited.most_common(8)],
                             hide_index=True)
            else:
                st.caption("No answers have used your files yet.")
        st.caption(f"Tokens used this session: {sum(m['tokens'] for m in answers):,}")