"""Streamlit front end for the FoodHub chatbot. All the chatbot logic is in the Flask backend."""
import os

import requests
import streamlit as st

DEFAULT_CUSTOMER = "C1014"
SUGGESTIONS = ["Where is my order?", "What did I order?", "Do I still need to pay?"]

st.set_page_config(page_title="FoodHub Support", page_icon="🍽️")
state = st.session_state


def backend_url() -> str:
    """BACKEND_URL from the environment or Streamlit secrets, else the backend container."""
    url = os.environ.get("BACKEND_URL")
    if not url:
        try:
            url = st.secrets["BACKEND_URL"]
        except (FileNotFoundError, KeyError):
            url = "http://backend:7860"
    return url.rstrip("/")


def call(method: str, path: str, **kwargs) -> requests.Response:
    """Call the backend. The long timeout allows for waits on the Groq rate limit."""
    return requests.request(method, backend_url() + path, timeout=300, **kwargs)


def new_chat() -> None:
    state.session_id = None
    state.history = []
    state.order_choices = []
    state.ended = False
    state.pending = None


def send(message: str) -> None:
    """Queue a message. It is answered further down, once the page is drawn with its inputs disabled."""
    state.pending = message


def show(role: str, text: str) -> None:
    with st.chat_message(role):
        st.markdown(text.replace("$", r"\$"))    # otherwise Streamlit reads $...$ as a formula


def ask_backend(message: str) -> None:
    """Send the message and store the reply."""
    try:
        response = call("POST", "/v1/chat", json={"session_id": state.session_id, "message": message})
        if response.status_code == 404:          # the backend restarted, so its chats are gone
            new_chat()
            state.notice = "Your previous chat expired, so I've started a new one. Please ask again."
            return
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError):
        reply = "I'm sorry, I couldn't reach the support service. Please try again in a moment."
    else:
        reply = data["reply"]
        state.orders, state.order_choices, state.ended = data["orders"], data["order_choices"], data["ended"]
    state.history += [("user", message), ("assistant", reply)]


# ---- Connect to the backend and start a chat ---------------------------------
if "history" not in state:
    new_chat()
try:
    if "customers" not in state:
        response = call("GET", "/v1/customers")
        response.raise_for_status()
        state.customers = response.json()["customers"]
    if "cust_id" not in state:
        state.cust_id = DEFAULT_CUSTOMER if DEFAULT_CUSTOMER in state.customers else state.customers[0]
    if state.session_id is None:
        response = call("POST", "/v1/sessions", json={"cust_id": state.cust_id})
        response.raise_for_status()
        state.session_id, state.orders = response.json()["session_id"], response.json()["orders"]
except (requests.RequestException, ValueError):
    st.title("FoodHub Support")
    st.error("The chat service isn't responding. Check that the backend is running, then reload the page.")
    st.stop()

busy = state.pending is not None

# ---- Sidebar: demo sign-in and the customer's orders ------------------------
with st.sidebar:
    st.selectbox("Signed in as", state.customers, key="cust_id", on_change=new_chat, disabled=busy,
                 help="Demo sign-in. A real app would take the customer from its own login.")
    st.subheader("Your orders")
    for order in state.orders:
        with st.container(border=True):
            st.markdown(f"**{order['items']}**")
            st.caption(f"{order['order_id']} · ordered at {order['ordered_at']}")
            st.write(order["status"])
    st.button("New chat", on_click=new_chat, disabled=busy, width="stretch")

# ---- Conversation -----------------------------------------------------------
st.title("FoodHub Support")
if "notice" in state:
    st.info(state.pop("notice"))
show("assistant", "Hi! How can I help you with your order today?")
for role, text in state.history:
    show(role, text)

# Shortcuts: starter questions, or the orders the chatbot has just offered
if not busy and not state.ended:
    items = {o["order_id"]: o["items"] for o in state.orders}
    if state.order_choices:
        choices = {f"{oid} · {items.get(oid, '')}": oid for oid in state.order_choices}
    else:
        choices = {} if state.history else {q: q for q in SUGGESTIONS}
    if choices:
        with st.container(horizontal=True):
            for label, message in choices.items():
                st.button(label, on_click=send, args=(message,))

if state.ended:
    st.info("This chat has ended.")
    st.button("Start a new chat", on_click=new_chat)
else:
    st.chat_input("Ask about your order", key="typed", max_chars=500, disabled=busy,
                  on_submit=lambda: send(state.typed))

if busy:
    show("user", state.pending)
    with st.chat_message("assistant"):
        with st.spinner("Checking… the first question about an order can take up to a minute."):
            ask_backend(state.pending)
    state.pending = None
    st.rerun()
