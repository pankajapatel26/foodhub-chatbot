# FoodHub support chatbot

A chatbot that answers customers' questions about their food orders. It looks the order up with an SQL agent, words the
answer politely, and flags questions the data can't answer for a human.

- `backend/`: Flask API with the chatbot (LangChain, LangGraph, Groq, SQLite)
- `frontend/`: Streamlit chat page

## Run it

You need Docker and a [Groq API key](https://console.groq.com/keys). In a GitHub Codespace, add the key as a Codespaces
secret named `GROQ_API_KEY`. Elsewhere, run `export GROQ_API_KEY=your-key` first.

```bash
docker network create foodhub-net

docker build -t foodhub-backend ./backend
docker build -t foodhub-frontend ./frontend

docker run -d --name backend --network foodhub-net -p 7860:7860 -e GROQ_API_KEY foodhub-backend
docker run -d --name frontend --network foodhub-net -p 8501:8501 foodhub-frontend
```

Open port 8501 for the chat page.

## Good to know

- Sign-in is a dropdown of sample customers. With real orders, take the customer ID from a login.
- Hand-overs to a human are recorded in memory only. Connect `_escalate` in `backend/chatbot.py` to a ticketing system.
- On Groq's free tier, the first question about an order can take up to a minute. If your plan allows more tokens per
  minute, set the `TPM_LIMIT` environment variable on the backend.
