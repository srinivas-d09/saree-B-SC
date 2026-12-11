"""Run with:  streamlit run app.py"""
import os
import re
from pathlib import Path

import chromadb
import pandas as pd
import streamlit as st
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()
BASE = Path(__file__).parent
PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()   # "gemini" (free tier) or "claude"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
TOP_SAREES = 4
TOP_FAQS = 2
MAX_HISTORY = 5          # keep odd so the slice starts with a user message
MAX_INPUT_CHARS = 500    # protects your API bill

SYSTEM_PROMPT = """You are the friendly sales assistant of a saree shop. Customers may write in English, Hindi, or Hinglish. Reply in the same language and style the customer uses.

Rules:
- Use ONLY the SHOP INFORMATION below. Never invent prices, stock, fabrics, offers, or policies.
- If a saree is marked OUT OF STOCK, say so and suggest similar available ones.
- If the information is missing or the customer needs something personal (order status, complaints, refunds, custom orders), say you will pass it to the team and ask them to share details on WhatsApp.
- Keep answers short and warm. Mention saree name, price in rupees, fabric and colour when recommending. Suggest at most 3 sarees.
- If asked something unrelated to the shop, politely steer back to sarees."""


@st.cache_resource(show_spinner="Loading search model (first time takes a minute)...")
def get_collection():
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    client = chromadb.PersistentClient(path=str(BASE / "chroma_db"))
    return client.get_collection("saree_shop", embedding_function=ef)


@st.cache_resource
def get_client():
    if PROVIDER == "claude":
        from anthropic import Anthropic
        return Anthropic()  # reads ANTHROPIC_API_KEY
    from google import genai
    return genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def generate(system, messages):
    """Send the prompt to the chosen provider and return the reply text."""
    client = get_client()
    if PROVIDER == "claude":
        resp = client.messages.create(
            model=CLAUDE_MODEL, max_tokens=500, system=system, messages=messages
        )
        return resp.content[0].text
    from google.genai import types
    contents = [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part(text=m["content"])],
        )
        for m in messages
    ]
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=system, max_output_tokens=600),
    )
    return resp.text


def load_sarees_live():
    """Re-read the CSV on every question so price and stock are never stale."""
    df = pd.read_csv(BASE / "data" / "sarees.csv", encoding="utf-8-sig").fillna("")
    return {str(r["id"]): r for r in df.to_dict("records")}


def find_max_price(text):
    """Pick up budgets like 'under 10000', 'below Rs 5,000', '8000 ke andar'."""
    t = text.lower().replace(",", "")
    m = re.search(r"(?:under|below|within|upto|up to|budget|less than|max)\D{0,6}(\d{3,6})", t)
    if not m:
        m = re.search(r"(\d{3,6})\s*(?:ke andar|se kam|tak|rupees|rs|inr)", t)
    return int(m.group(1)) if m else None


def retrieve(query, max_price):
    col = get_collection()
    where = {"type": "saree"}
    if max_price:
        where = {"$and": [{"type": "saree"}, {"price": {"$lte": max_price}}]}
    saree_hits = col.query(query_texts=[query], n_results=TOP_SAREES, where=where)
    faq_hits = col.query(query_texts=[query], n_results=TOP_FAQS, where={"type": "faq"})

    live = load_sarees_live()
    lines = []
    for meta in saree_hits["metadatas"][0]:
        r = live.get(meta["id"])
        if not r:
            continue
        stock = "OUT OF STOCK" if int(r["stock"]) <= 0 else f"in stock ({r['stock']} left)"
        lines.append(
            f"SAREE {r['id']}: {r['name']} | fabric: {r['fabric']} | colour: {r['color']} | "
            f"work: {r['work']} | occasion: {r['occasion']} | length: {r['length']} | "
            f"price: Rs {r['price']} | {stock} | care: {r['care']}"
        )
    for doc in faq_hits["documents"][0]:
        lines.append("FAQ: " + doc.replace("\n", " "))
    return "\n".join(lines) or "No matching information found."


def answer(messages):
    last_user = messages[-1]["content"]
    prev_users = [m["content"] for m in messages[:-1] if m["role"] == "user"]
    query = last_user + (" " + prev_users[-1] if prev_users else "")  # helps follow-ups
    context = retrieve(query, find_max_price(last_user))

    return generate(
        SYSTEM_PROMPT + "\n\nSHOP INFORMATION:\n" + context,
        messages[-MAX_HISTORY:],
    )


# ---------------- UI ----------------
st.set_page_config(page_title="Saree Shop Assistant", page_icon="🥻")
st.title("🥻 Saree Shop Assistant")
st.caption("Ask about sarees, prices, delivery, returns... in English, Hindi or Hinglish.")

KEY_NAME = "ANTHROPIC_API_KEY" if PROVIDER == "claude" else "GEMINI_API_KEY"
if not os.getenv(KEY_NAME):
    st.error(f"{KEY_NAME} is missing. Copy .env.example to .env and add your key.")
    st.stop()
if not (BASE / "chroma_db").exists():
    st.error("Search index not found. Run:  python ingest.py")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
if st.sidebar.button("Clear chat"):
    st.session_state.messages = []
    st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if prompt := st.chat_input("Type your question..."):
    prompt = prompt[:MAX_INPUT_CHARS]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Checking our collection..."):
                reply = answer(st.session_state.messages)
        except Exception as e:
            reply = "Sorry, something went wrong. Please try again, or message us on WhatsApp."
            st.caption(f"(debug: {type(e).__name__})")
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
