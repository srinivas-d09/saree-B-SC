"""Web API for the saree chatbot.  Run with:  uvicorn api:app --reload
Same retrieval + prompt logic as app.py, plus real-time Admin panel for
uploading real saree photos and live catalog/chatbot updates.
Serves frontend/index.html at http://127.0.0.1:8000
Serves frontend/admin.html at http://127.0.0.1:8000/admin
"""
import base64
import csv
import os
import re
import threading
import urllib.parse
import urllib.request
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Optional

import chromadb
import pandas as pd
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()
BASE = Path(__file__).parent
IMAGES_DIR = BASE / "frontend" / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
SHOP_NAME = os.getenv("SHOP_NAME", "Saree Shop")
WHATSAPP_NUMBER = os.getenv("WHATSAPP_NUMBER", "")  # digits only, with country code e.g. 919876543210
SHOP_UPI_ID = os.getenv("SHOP_UPI_ID", "")
CALLMEBOT_APIKEY = os.getenv("CALLMEBOT_APIKEY", "")
ADMIN_PIN = os.getenv("ADMIN_PIN", "").strip()  # optional PIN for /admin

ORDER_LOCK = threading.Lock()
TOP_SAREES = 4
TOP_FAQS = 2
MAX_HISTORY = 5
MAX_INPUT_CHARS = 500
SAREE_COLS = ["id", "name", "fabric", "color", "price", "occasion", "work", "length", "stock", "care", "image_url"]

SYSTEM_PROMPT = """You are the friendly sales assistant of a saree shop. Customers may write in English, Hindi, or Hinglish. Reply in the same language and style the customer uses.

Rules:
- Use ONLY the SHOP INFORMATION below. Never invent prices, stock, fabrics, offers, or policies.
- If a saree is marked OUT OF STOCK, say so and suggest similar available ones.
- If the information is missing or the customer needs something personal (order status, complaints, refunds, custom orders), say you will pass it to the team and ask them to share details on WhatsApp.
- Keep answers short and warm. Mention saree name, price in rupees, fabric and colour when recommending. Suggest at most 3 sarees.
- If asked something unrelated to the shop, politely steer back to sarees."""


# ---------------- core logic ----------------
@lru_cache(maxsize=1)
def get_embed_fn():
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)


@lru_cache(maxsize=1)
def get_chroma_client():
    return chromadb.PersistentClient(path=str(BASE / "chroma_db"))


def get_collection():
    client = get_chroma_client()
    return client.get_or_create_collection(
        "saree_shop",
        embedding_function=get_embed_fn(),
        metadata={"hnsw:space": "cosine"},
    )


def saree_to_doc(r):
    return (
        f"{r['name']}. Fabric: {r['fabric']}. Colour: {r['color']}. "
        f"Work: {r['work']}. Occasion: {r['occasion']}. Care: {r['care']}."
    )


def sync_saree_to_chroma(r):
    """Immediately upsert a single saree into ChromaDB so chatbot sees it live."""
    try:
        col = get_collection()
        col.upsert(
            ids=[f"saree-{r['id']}"],
            documents=[saree_to_doc(r)],
            metadatas=[{"type": "saree", "id": str(r["id"]), "price": int(r["price"])}],
        )
    except Exception as e:  # noqa: BLE001
        print("chroma upsert warning:", repr(e))


def delete_saree_from_chroma(saree_id: str):
    """Immediately remove a saree from ChromaDB."""
    try:
        col = get_collection()
        col.delete(ids=[f"saree-{saree_id}"])
    except Exception as e:  # noqa: BLE001
        print("chroma delete warning:", repr(e))


def reindex_all():
    """Rebuild the entire ChromaDB index from data/sarees.csv and data/faq.csv."""
    client = get_chroma_client()
    try:
        client.delete_collection("saree_shop")
    except Exception:
        pass
    col = client.create_collection(
        "saree_shop", embedding_function=get_embed_fn(), metadata={"hnsw:space": "cosine"}
    )
    sarees = pd.read_csv(BASE / "data" / "sarees.csv", encoding="utf-8-sig", dtype={"id": str}).fillna("")
    ids, docs, metas = [], [], []
    for r in sarees.to_dict("records"):
        ids.append(f"saree-{r['id']}")
        docs.append(saree_to_doc(r))
        metas.append({"type": "saree", "id": str(r["id"]), "price": int(float(r["price"] or 0))})

    faq_path = BASE / "data" / "faq.csv"
    faq_count = 0
    if faq_path.exists():
        faq = pd.read_csv(faq_path, encoding="utf-8-sig").fillna("")
        faq_count = len(faq)
        for i, r in enumerate(faq.to_dict("records")):
            ids.append(f"faq-{i}")
            docs.append(f"Q: {r['question']}\nA: {r['answer']}")
            metas.append({"type": "faq", "id": str(i)})

    if ids:
        col.add(ids=ids, documents=docs, metadatas=metas)
    return len(sarees), faq_count


@lru_cache(maxsize=1)
def get_client():
    if PROVIDER == "claude":
        from anthropic import Anthropic
        return Anthropic()
    from google import genai
    return genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def generate(system, messages):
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


def load_sarees_df():
    path = BASE / "data" / "sarees.csv"
    if not path.exists():
        return pd.DataFrame(columns=SAREE_COLS)
    df = pd.read_csv(path, encoding="utf-8-sig", dtype={"id": str}).fillna("")
    for col in SAREE_COLS:
        if col not in df.columns:
            df[col] = ""
    return df[SAREE_COLS]


def load_sarees_live():
    df = load_sarees_df()
    return {str(r["id"]): r for r in df.to_dict("records")}


def find_max_price(text):
    t = text.lower().replace(",", "")
    m = re.search(r"(?:under|below|within|upto|up to|budget|less than|max)\D{0,6}(\d{3,6})", t)
    if not m:
        m = re.search(r"(\d{3,6})\s*(?:ke andar|se kam|tak|rupees|rs|inr)", t)
    return int(m.group(1)) if m else None


def retrieve(query, max_price):
    """Returns (context_text_for_llm, list_of_saree_rows_found)."""
    col = get_collection()
    if col.count() == 0:
        reindex_all()
        col = get_collection()
    where = {"type": "saree"}
    if max_price:
        where = {"$and": [{"type": "saree"}, {"price": {"$lte": max_price}}]}
    saree_hits = col.query(query_texts=[query], n_results=TOP_SAREES, where=where)
    faq_hits = col.query(query_texts=[query], n_results=TOP_FAQS, where={"type": "faq"})

    live = load_sarees_live()
    lines, rows = [], []
    for meta in saree_hits["metadatas"][0]:
        r = live.get(meta["id"])
        if not r:
            continue
        rows.append(r)
        stock = "OUT OF STOCK" if int(float(r["stock"] or 0)) <= 0 else f"in stock ({int(float(r['stock']))} left)"
        lines.append(
            f"SAREE {r['id']}: {r['name']} | fabric: {r['fabric']} | colour: {r['color']} | "
            f"work: {r['work']} | occasion: {r['occasion']} | length: {r['length']} | "
            f"price: Rs {int(float(r['price'] or 0))} | {stock} | care: {r['care']}"
        )
    for doc in faq_hits["documents"][0]:
        lines.append("FAQ: " + doc.replace("\n", " "))
    return ("\n".join(lines) or "No matching information found."), rows


def answer(messages):
    last_user = messages[-1]["content"]
    prev_users = [m["content"] for m in messages[:-1] if m["role"] == "user"]
    query = last_user + (" " + prev_users[-1] if prev_users else "")
    context, rows = retrieve(query, find_max_price(last_user))
    reply = generate(SYSTEM_PROMPT + "\n\nSHOP INFORMATION:\n" + context, messages[-MAX_HISTORY:])

    low = reply.lower()
    cards = [
        {
            "id": str(r["id"]),
            "name": r["name"],
            "fabric": r["fabric"],
            "color": r["color"],
            "price": int(float(r["price"] or 0)),
            "occasion": r["occasion"],
            "stock": int(float(r["stock"] or 0)),
            "image_url": r.get("image_url", "") or "",
        }
        for r in rows
        if r["name"].lower() in low
    ][:3]
    return reply, cards


# ---------------- API ----------------
app = FastAPI(title="Saree Chatbot API")


class Msg(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=4000)


class ChatIn(BaseModel):
    messages: list[Msg] = Field(min_length=1, max_length=50)


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/api/config")
def config():
    return {
        "shop_name": SHOP_NAME,
        "whatsapp": WHATSAPP_NUMBER,
        "max_chars": MAX_INPUT_CHARS,
        "upi_id": SHOP_UPI_ID,
        "admin_pin_required": bool(ADMIN_PIN),
    }


# ---------------- shop: products + orders ----------------
def saree_json(r):
    out = {}
    for k in SAREE_COLS:
        if k in ("price", "stock"):
            out[k] = int(float(r[k] or 0))
        else:
            out[k] = str(r[k])
    return out


@app.get("/api/products")
def products():
    return [saree_json(r) for r in load_sarees_live().values()]


class OrderIn(BaseModel):
    saree_id: str = Field(max_length=20)
    qty: int = Field(default=1, ge=1, le=5)
    name: str = Field(min_length=2, max_length=60)
    phone: str = Field(pattern=r"^[6-9]\d{9}$")
    address: str = Field(min_length=5, max_length=300)
    payment: str = Field(pattern="^(cash|upi|card)$")


def send_whatsapp(text):
    """Free WhatsApp alert to the SHOP OWNER via CallMeBot. Returns True if sent."""
    if not (CALLMEBOT_APIKEY and WHATSAPP_NUMBER):
        return False
    url = (
        "https://api.callmebot.com/whatsapp.php?phone="
        + WHATSAPP_NUMBER
        + "&text="
        + urllib.parse.quote(text)
        + "&apikey="
        + CALLMEBOT_APIKEY
    )
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.status == 200
    except Exception as e:  # noqa: BLE001
        print("whatsapp error:", repr(e))
        return False


@app.post("/api/order")
def order(o: OrderIn):
    if o.payment == "card":
        raise HTTPException(400, "Card payment is not enabled yet. Please choose UPI or Cash on Delivery.")
    path = BASE / "data" / "sarees.csv"
    with ORDER_LOCK:
        df = load_sarees_df()
        idx = df.index[df["id"] == o.saree_id]
        if len(idx) == 0:
            raise HTTPException(404, "Saree not found.")
        i = idx[0]
        if int(float(df.at[i, "stock"] or 0)) < o.qty:
            raise HTTPException(409, "Sorry, this saree just went out of stock.")
        df.at[i, "stock"] = int(float(df.at[i, "stock"] or 0)) - o.qty
        df.to_csv(path, index=False, encoding="utf-8-sig")
        total = int(float(df.at[i, "price"] or 0)) * o.qty
        order_id = "ORD" + datetime.now().strftime("%y%m%d%H%M%S")
        status = "Confirmed (Cash on Delivery)" if o.payment == "cash" else "Awaiting UPI verification"
        opath = BASE / "data" / "orders.csv"
        new = not opath.exists()
        with open(opath, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["order_id", "time", "saree_id", "saree", "qty", "total", "payment", "status", "name", "phone", "address"])
            w.writerow([
                order_id, datetime.now().isoformat(timespec="seconds"), o.saree_id, df.at[i, "name"],
                o.qty, total, o.payment, status, o.name, o.phone, o.address
            ])
    msg = (
        f"New order {order_id}\n{df.at[i, 'name']} x{o.qty} = Rs {total}\nPayment: {o.payment.upper()} - {status}\n"
        f"Customer: {o.name}, {o.phone}\nAddress: {o.address}"
    )
    shop_notified = send_whatsapp(msg)
    cust_text = (
        f"Hi {SHOP_NAME}, I placed order {order_id}: {df.at[i, 'name']} x{o.qty}, Rs {total}, "
        f"payment {o.payment.upper()}. Name: {o.name}, Address: {o.address}"
    )
    wa_link = ("https://wa.me/" + WHATSAPP_NUMBER + "?text=" + urllib.parse.quote(cust_text)) if WHATSAPP_NUMBER else ""
    return {
        "order_id": order_id,
        "total": total,
        "status": status,
        "shop_notified": shop_notified,
        "whatsapp_link": wa_link,
    }


# ---------------- admin: real-time saree & photo management ----------------
def check_pin(pin: Optional[str]):
    if ADMIN_PIN and (pin or "").strip() != ADMIN_PIN:
        raise HTTPException(403, "Invalid Admin PIN.")


def save_uploaded_image(saree_id: str, data_url: str) -> str:
    """Decode base64 data URL from browser and save to frontend/images/."""
    m = re.match(r"^data:image/(png|jpeg|jpg|webp|gif);base64,(.+)$", data_url, re.IGNORECASE | re.DOTALL)
    if not m:
        raise HTTPException(400, "Invalid image format. Please upload JPG, PNG, or WEBP.")
    ext = m.group(1).lower().replace("jpeg", "jpg")
    raw = base64.b64decode(m.group(2))
    if len(raw) > 8 * 1024 * 1024:
        raise HTTPException(400, "Image too large (max 8 MB).")
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "", saree_id) or "saree"
    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    fname = f"{safe_id}_{stamp}.{ext}"
    (IMAGES_DIR / fname).write_bytes(raw)
    return f"/static/images/{fname}"


class SareeSaveIn(BaseModel):
    pin: Optional[str] = ""
    id: Optional[str] = ""
    name: str = Field(min_length=2, max_length=120)
    fabric: str = Field(default="Silk", max_length=60)
    color: str = Field(default="Red", max_length=60)
    price: int = Field(ge=1, le=500000)
    occasion: str = Field(default="Festive", max_length=80)
    work: str = Field(default="Zari border", max_length=120)
    length: str = Field(default="6.3m with blouse piece", max_length=80)
    stock: int = Field(default=1, ge=0, le=10000)
    care: str = Field(default="Dry clean only", max_length=120)
    image_url: Optional[str] = ""
    image_data: Optional[str] = ""  # base64 data URL if user uploaded a photo


class PinIn(BaseModel):
    pin: Optional[str] = ""


def next_saree_id(df: pd.DataFrame) -> str:
    nums = []
    for sid in df["id"].astype(str):
        m = re.match(r"^S(\d+)$", sid.strip(), re.IGNORECASE)
        if m:
            nums.append(int(m.group(1)))
    nxt = (max(nums) + 1) if nums else 1
    return f"S{nxt:03d}"


@app.post("/api/admin/saree")
def admin_save_saree(body: SareeSaveIn):
    check_pin(body.pin)
    path = BASE / "data" / "sarees.csv"
    with ORDER_LOCK:
        df = load_sarees_df()
        sid = (body.id or "").strip()
        is_new = not sid or sid not in set(df["id"].astype(str))
        if is_new:
            sid = sid or next_saree_id(df)

        img_url = (body.image_url or "").strip()
        if body.image_data:
            img_url = save_uploaded_image(sid, body.image_data)

        row = {
            "id": sid,
            "name": body.name.strip(),
            "fabric": body.fabric.strip(),
            "color": body.color.strip(),
            "price": int(body.price),
            "occasion": body.occasion.strip(),
            "work": body.work.strip(),
            "length": body.length.strip(),
            "stock": int(body.stock),
            "care": body.care.strip(),
            "image_url": img_url,
        }

        if is_new:
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        else:
            idx = df.index[df["id"] == sid][0]
            for k, v in row.items():
                df.at[idx, k] = v

        df.to_csv(path, index=False, encoding="utf-8-sig")

    sync_saree_to_chroma(row)
    return {"ok": True, "saree": saree_json(row)}


@app.post("/api/admin/saree/{saree_id}/delete")
def admin_delete_saree(saree_id: str, body: PinIn):
    check_pin(body.pin)
    path = BASE / "data" / "sarees.csv"
    with ORDER_LOCK:
        df = load_sarees_df()
        if saree_id not in set(df["id"].astype(str)):
            raise HTTPException(404, "Saree not found.")
        df = df[df["id"] != saree_id]
        df.to_csv(path, index=False, encoding="utf-8-sig")
    delete_saree_from_chroma(saree_id)
    return {"ok": True}


@app.post("/api/admin/reindex")
def admin_reindex(body: PinIn):
    check_pin(body.pin)
    s_count, f_count = reindex_all()
    return {"ok": True, "sarees": s_count, "faqs": f_count}


@app.post("/api/admin/orders")
def admin_orders(body: PinIn):
    check_pin(body.pin)
    opath = BASE / "data" / "orders.csv"
    if not opath.exists():
        return []
    df = pd.read_csv(opath, encoding="utf-8-sig").fillna("")
    return df.iloc[::-1].to_dict("records")


@app.get("/api/health")
def health():
    key = "ANTHROPIC_API_KEY" if PROVIDER == "claude" else "GEMINI_API_KEY"
    return {
        "ok": bool(os.getenv(key)) and (BASE / "chroma_db").exists(),
        "api_key_set": bool(os.getenv(key)),
        "index_built": (BASE / "chroma_db").exists(),
    }


@app.post("/api/chat")
def chat(body: ChatIn):
    msgs = [{"role": m.role, "content": m.content[:MAX_INPUT_CHARS]} for m in body.messages]
    if msgs[-1]["role"] != "user":
        raise HTTPException(400, "Last message must be from the user.")
    h = health()
    if not h["ok"]:
        raise HTTPException(503, "Server not ready: check API key in .env and run python ingest.py")
    try:
        reply, cards = answer(msgs)
    except Exception as e:  # noqa: BLE001
        print("chat error:", repr(e))
        raise HTTPException(500, "Sorry, something went wrong. Please try again.")
    return {"reply": reply, "sarees": cards}


# ---------------- frontend ----------------
@app.get("/")
def index():
    return FileResponse(BASE / "frontend" / "index.html")


@app.get("/admin")
def admin_page():
    return FileResponse(BASE / "frontend" / "admin.html")


app.mount("/static", StaticFiles(directory=BASE / "frontend"), name="static")
