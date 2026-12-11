# Saree Shop RAG Chatbot (free, laptop friendly)

Local: embeddings + Chroma search. Cloud: Gemini FREE tier writes the answers.
Two front ends: a custom website chat (recommended) and the original Streamlit app.

## Setup (Windows)
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      (paste your free Gemini key from aistudio.google.com/apikey, set SHOP_NAME / WHATSAPP_NUMBER)
python ingest.py            (builds the search index; re-run after editing the CSVs)
uvicorn api:app --reload    (website chat -> http://127.0.0.1:8000)
```
Shortcut: double-click `run.bat` (does all of the above).

Original Streamlit UI still works: `streamlit run app.py`

## Shop features (new)
- Product grid like Amazon/Myntra/Flipkart: search, occasion filters, sort by price.
- Click a saree -> details page -> **Purchase saree** -> name, mobile, address + **UPI / Cash / Card**.
- **Cash** -> "Successfully purchased!", stock goes down, order saved to `data/orders.csv`.
- **WhatsApp (free):** the shop owner gets an automatic WhatsApp alert through CallMeBot (set `CALLMEBOT_APIKEY` + `WHATSAPP_NUMBER` in `.env`), and the customer's WhatsApp opens with the order details pre-filled to send to the shop.
- **UPI:** set `SHOP_UPI_ID`; customer sees a QR / UPI app link, order is saved as "Awaiting UPI verification" (check your UPI app before shipping).
- **Card:** shown as "coming soon". Real card payments need a gateway such as Razorpay (free test mode, fees on live payments).
- Round chatbot button in the bottom-right corner; sarees it suggests can be tapped to buy.

## Files
- `api.py`            web API + serves the website (same logic as app.py)
- `frontend/index.html` the chat website (product cards, chips, dark mode, WhatsApp button)
- `app.py`            original Streamlit version
- `ingest.py`         builds the search index
- `data/sarees.csv`   one row per saree. Price/stock re-read live on every question. Add `image_url` links for photos on the cards.
- `data/faq.csv`      replace every "EDIT ME" answer with your real policies

## Free tier notes
- Gemini free tier has daily limits (about 250 messages/day on 2.5 Flash at last check). If it runs out, set `GEMINI_MODEL=gemini-2.5-flash-lite` in `.env`.
- Free-tier prompts may be used by Google to improve its products: tell customers not to type personal details.
- First run downloads the embedding model (about 470 MB) once.
- Budget filters ("under 10000") are parsed from the message; other numeric logic is not.
