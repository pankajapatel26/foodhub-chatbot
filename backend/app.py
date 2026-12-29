"""Flask API for the FoodHub chatbot."""
import secrets
import threading
from collections import OrderedDict

from flask import Flask, jsonify, request

from chatbot import FoodHubChatbot
from database import STATUS_LABELS, get_customer_ids, get_customer_orders

MAX_SESSIONS = 500          # the oldest chats are dropped after this many
MAX_MESSAGE_CHARS = 500

foodhub_chatbot_api = Flask("FoodHub Chatbot")

# session_id -> (chatbot, lock). Kept in memory, so the API must run as ONE process (see the Dockerfile).
sessions = OrderedDict()


def customer_orders(cust_id):
    """The customer's orders, with friendly status names, for the front end to show."""
    return [{"order_id": o["order_id"], "items": o["item_in_order"], "ordered_at": o["order_time"],
             "status": STATUS_LABELS.get(o["order_status"], o["order_status"])}
            for o in get_customer_orders(cust_id)]


@foodhub_chatbot_api.get("/")
def home():
    return "Welcome to the FoodHub Chatbot API!"


@foodhub_chatbot_api.get("/v1/customers")
def customers():
    """Customer IDs for the demo sign-in list."""
    return jsonify(customers=get_customer_ids())


@foodhub_chatbot_api.post("/v1/sessions")
def start_session():
    """Start a chat. Body: {"cust_id": "C1014"}"""
    data = request.get_json(silent=True)
    cust_id = str(data.get("cust_id", "")).strip().upper() if isinstance(data, dict) else ""
    if cust_id not in get_customer_ids():
        return jsonify(error="Unknown customer."), 404
    session_id = secrets.token_urlsafe(16)
    sessions[session_id] = (FoodHubChatbot(cust_id), threading.Lock())
    while len(sessions) > MAX_SESSIONS:
        sessions.popitem(last=False)
    return jsonify(session_id=session_id, orders=customer_orders(cust_id)), 201


@foodhub_chatbot_api.post("/v1/chat")
def chat():
    """Send one message. Body: {"session_id": "...", "message": "Where is my order?"}"""
    data = request.get_json(silent=True)
    data = data if isinstance(data, dict) else {}
    session = sessions.get(str(data.get("session_id")))
    if session is None:
        return jsonify(error="This chat has expired."), 404
    message = data.get("message")
    if not isinstance(message, str) or not message.strip() or len(message) > MAX_MESSAGE_CHARS:
        return jsonify(error=f"Send a message of 1 to {MAX_MESSAGE_CHARS} characters."), 400

    bot, lock = session
    with lock:                                   # one message at a time per chat
        reply = bot.chat(message)
        return jsonify(reply=reply, order_choices=bot.menu, ended=bot.ended,
                       orders=customer_orders(bot.cust_id))


if __name__ == "__main__":
    foodhub_chatbot_api.run(host="0.0.0.0", port=7860)
