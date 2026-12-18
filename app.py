"""Streamlit front end for editor.py.   Run:  streamlit run app.py"""
import hashlib
import os
import shutil
import threading
from pathlib import Path

import pandas as pd
import pymupdf as fitz
import streamlit as st
from dotenv import load_dotenv

# Read .env from the app's own folder (not the current directory), before the local imports.
ENV_FILE = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_FILE, override=True, encoding="utf-8-sig")   # utf-8-sig: Notepad's BOM is harmless


def find_tesseract():
    """Resolve TESSERACT_CMD (quotes, a folder, or an .exe) or PATH. Returns a path or None."""
    configured = (os.getenv("TESSERACT_CMD") or "").strip().strip("\"'")
    candidates = []
    if configured:
        p = Path(os.path.expandvars(os.path.expanduser(configured)))
        candidates += [p, p / "tesseract.exe", p / "tesseract"]
    candidates += [Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
                   Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe")]
    for c in candidates:
        if c.is_file():
            return str(c)
    return shutil.which("tesseract")


TESSERACT = find_tesseract()
if TESSERACT:
    os.environ["TESSERACT_CMD"] = TESSERACT     # editor.py reads this when it runs OCR

import nl
from editor import apply_edit_plan, extract_text

st.set_page_config(page_title="PDF editor", layout="wide")


@st.cache_resource
def engine_lock():
    return threading.Lock()     # MuPDF is not safe to use from two sessions at once


@st.cache_data(show_spinner=False, max_entries=20)
def preview(pdf: bytes, index: int) -> bytes:
    with engine_lock(), fitz.open(stream=pdf, filetype="pdf") as doc:
        return doc[index].get_pixmap(dpi=110).tobytes("png")


st.title("PDF editor")
st.caption("Change wording and body text size while keeping the page design.")

if not TESSERACT:
    st.error(f"Tesseract OCR was not found. TESSERACT_CMD is {os.getenv('TESSERACT_CMD')!r}.")
    st.write(f"The app looked for the settings file here: `{ENV_FILE}`")
    st.write(f"File exists: **{ENV_FILE.exists()}**")
    others = sorted(p.name for p in ENV_FILE.parent.glob(".env*"))
    st.write(f"Files starting with .env in that folder: `{others}`")
    st.write("It must be named exactly `.env` (not `.env.txt`) and contain a line like "
             "`TESSERACT_CMD=C:\\Program Files\\Tesseract-OCR\\tesseract.exe`. "
             "Save it, then restart Streamlit.")
    st.stop()

upload = st.file_uploader("Upload a PDF", type="pdf")
if not upload:
    st.stop()
source = upload.getvalue()
try:
    with engine_lock(), fitz.open(stream=source, filetype="pdf") as doc:
        if doc.needs_pass:
            raise ValueError("it is password protected")
        page_count = len(doc)
except Exception as exc:
    st.error(f"This PDF could not be opened: {exc}")
    st.stop()
file_id = hashlib.sha1(source).hexdigest()
pages = list(range(1, page_count + 1))

@st.cache_data(show_spinner=False, max_entries=5)
def page_text(pdf: bytes) -> dict:
    with engine_lock():
        return extract_text(pdf)


def run_edit(operations: list):
    """Apply a plan and remember the result for the download section."""
    st.session_state.pop("result", None)
    try:
        with st.spinner("Updating the PDF..."), engine_lock():
            output, reports = apply_edit_plan(source, {"operations": operations})
        st.session_state.result = (file_id, operations, output, reports)
    except Exception as exc:
        st.error(f"The PDF could not be updated: {exc}")


def describe(op: dict) -> str:
    if op["operation"] == "replace_text":
        return f"Page {op['page']}: replace\n\n> {op['target_text']}\n\nwith\n\n> {op['replacement_text']}"
    return f"Page {op['page']}: change body text size by {op['font_size_delta']:+g} pt"


if st.session_state.get("file_id") != file_id:     # new upload, new conversation
    st.session_state.update(file_id=file_id, chat=[], proposal=[])
    st.session_state.pop("result", None)

chat_tab, form_tab = st.tabs(["Chat", "Form"])

with chat_tab:
    st.caption("Describe the changes in your own words. Your messages and the text of this PDF "
               "are sent to Groq, so use it only if you are allowed to share them.")
    api_key = os.getenv("GROQ_API_KEY") or st.text_input("Groq API key", type="password")
    if not api_key:
        st.info("Enter a Groq API key to use chat. The Form tab works without one.")
    for message in st.session_state.chat:
        st.chat_message(message["role"]).markdown(message["content"])
    with st.form("chat-form", clear_on_submit=True):
        request = st.text_area("Your request", placeholder=
                               "On the first case study, say 'the baby' instead of 'he'...")
        sent = st.form_submit_button("Send", disabled=not api_key)
    if sent and request.strip():
        history = st.session_state.chat + [{"role": "user", "content": request.strip()}]
        try:
            with st.spinner("Reading the PDF and planning the changes..."):
                reply, proposal = nl.plan_from_request(history, page_text(source), api_key)
        except Exception as exc:
            st.error(f"Groq request failed: {exc}")
        else:
            st.session_state.chat = history + [{"role": "assistant", "content": reply or "Done."}]
            st.session_state.proposal = proposal
            st.session_state.pop("result", None)
            st.rerun()
    if st.session_state.proposal:
        st.markdown("**Proposed changes. Nothing is applied until you confirm.**")
        for op in st.session_state.proposal:
            st.info(describe(op))
        if st.button("Apply these changes", type="primary"):
            run_edit(st.session_state.proposal)

with form_tab:
    st.subheader("1. Change wording")
    st.caption("Enter a phrase exactly as it appears. It must occur only once on that page, "
               "so include a few neighbouring words.")
    count = int(st.number_input("How many wording changes?", 0, 20, 1, key=f"count-{file_id}"))
    rows = []
    for i in range(count):
        col1, col2, col3 = st.columns([1, 4, 4])
        rows.append((
            col1.selectbox("Page", pages, index=min(1, page_count - 1), key=f"page-{file_id}-{i}"),
            col2.text_input("Find", key=f"find-{file_id}-{i}"),
            col3.text_input("Replace with", key=f"new-{file_id}-{i}"),
        ))

    st.subheader("2. Change body text size")
    left, right = st.columns([1, 2])
    delta = left.number_input("Increase by (points)", -2.0, 3.0, 0.0, 0.25)
    size_pages = right.multiselect("On pages", pages, default=pages[1:], key=f"pages-{file_id}",
                                   help="The first page is left out so the cover is not touched.")

    # Build the edit plan from the form.
    operations, problems = [], []
    for number, (page, find, new) in enumerate(rows, start=1):
        find, new = find.strip(), new.strip()
        if not find and not new:
            continue
        if not find or not new:
            problems.append(f"Change {number}: fill in both Find and Replace with.")
            continue
        operations.append({"page": page, "operation": "replace_text",
                           "target_text": find, "replacement_text": new})
    if delta:
        operations += [{"page": p, "operation": "change_font_size", "font_size_delta": delta}
                       for p in size_pages]

    if st.button("Update PDF", type="primary"):
        if problems:
            for message in problems:
                st.error(message)
        elif not operations:
            st.warning("Add a wording change or a text size change first.")
        else:
            run_edit(operations)

result = st.session_state.get("result")
if not result or result[0] != file_id:
    st.stop()
_, applied, output, reports = result
st.caption(f"Result of the last update ({len(applied)} operations).")

st.subheader("3. Check and download")
done = [r for r in reports if r["status"] == "success"]
for r in reports:
    if r["status"] == "success":
        st.success(f"Page {r['page']}: updated")
    else:
        st.error(f"Page {r['page']}: NOT changed. {r['message']}")

review = [{"Page": r["page"], "Word": w["word"], "Other reading": w["other_reading"],
           "Context": w["context"]} for r in done for w in r.get("review", [])]
if review:
    st.warning("Please check these words against the original before publishing.")
    st.dataframe(pd.DataFrame(review), hide_index=True)

if not done:
    st.stop()
name = upload.name.rsplit(".", 1)[0] + "_updated.pdf"
st.download_button("Download updated PDF", output, name, "application/pdf", type="primary")

view = st.selectbox("Preview page", [r["page"] for r in done])
before, after = st.columns(2)
before.image(preview(source, view - 1), caption="Original")
after.image(preview(output, view - 1), caption="Updated")