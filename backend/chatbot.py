"""The multi-turn chatbot. It has no UI code, so any front end can use it."""
import logging
import re
from typing import Any, Dict, List, Optional

from agents import fetch_order_context, order_query_tool, understand_message, write_reply
from database import OPEN_STATUSES, describe_order, get_customer_orders
from guardrails import input_is_safe, output_is_safe

logger = logging.getLogger(__name__)


class FoodHubChatbot:
    """Multi-turn customer support chat for one logged-in customer."""

    DECLINE = ("I'm sorry, but I can't help with that. I can only share details of your own FoodHub orders. "
               "Is there something about your order I can check for you?")

    def __init__(self, cust_id: str):
        self.cust_id = cust_id.strip().upper()
        self.history: List[Dict[str, str]] = []
        self.current_order: Optional[str] = None
        self.pending_question: Optional[str] = None
        self.menu: List[str] = []                     # order IDs in the list last shown to the customer
        self.context_cache: Dict[str, tuple] = {}     # order_id -> (database row, SQL agent output)
        self.escalations: List[Dict[str, Any]] = []
        self.ended = False

    # ---- public entry point -------------------------------------------------
    def chat(self, message: str) -> str:
        """Take one customer message and return the chatbot's reply."""
        message = message.strip()
        if not message:
            return "Please type your question and I'll be glad to help."
        try:
            reply = self._respond(message)
        except Exception:                             # keep the chat alive if an API call fails
            logger.exception("Could not answer the message")
            reply = "I'm sorry, I'm having trouble looking that up right now. Please try again in a moment."
        self.history += [{"role": "Customer", "text": message}, {"role": "Assistant", "text": reply}]
        return reply

    # ---- deciding what to do ------------------------------------------------
    def _respond(self, message: str) -> str:
        if not input_is_safe(message, self.cust_id):
            return self.DECLINE

        orders = get_customer_orders(self.cust_id)    # re-read each turn so statuses are current
        picked = self._direct_pick(message)
        if picked:                                    # "2" or "O12489": no LLM call needed
            return self._select_order(picked, None, orders)

        result = understand_message(message, self.history, orders, self.current_order)
        intent = result["intent"]

        if intent == "unsafe":
            return self.DECLINE
        if intent == "off_topic":
            return "I can only help with your FoodHub orders. Is there an order you'd like me to check?"
        if intent == "greeting":
            return "Hi there! I can help with your order's status, delivery time, items or payment. What do you need?"
        if intent == "thanks":
            return "You're welcome! Is there anything else I can help you with?"
        if intent == "goodbye":
            self.ended = True
            return "Thank you for choosing FoodHub. Have a great day!"
        if intent == "human":
            return self._escalate(message)
        if intent == "order_help":
            self.current_order = None
            self.pending_question = None
            opening = "Hi there, let me help you with that." if not self.history else "Sure, let me help you with that."
            return self._show_orders(orders, opening)

        return self._select_order(result["order_id"] or self.current_order, result["question"], orders)

    def _direct_pick(self, message: str) -> Optional[str]:
        """Recognise a bare order ID, or a number from the list just shown."""
        text = message.strip(" .#!").upper()
        if re.fullmatch(r"O\d{5}", text):
            return text
        if text.isdigit() and 1 <= int(text) <= len(self.menu):
            return self.menu[int(text) - 1]
        return None

    def _select_order(self, order_id: Optional[str], question: Optional[str], orders: List[Dict[str, Any]]) -> str:
        """Work out which order the question is about, then answer it."""
        question = question or self.pending_question
        if not order_id and len(orders) == 1:         # only one order, so there is nothing to choose
            order_id = orders[0]["order_id"]
        if not order_id:
            self.pending_question = question
            return self._show_orders(orders, "I can check that for you.")

        order_id = str(order_id).strip().upper()
        order = next((o for o in orders if o["order_id"] == order_id), None)
        if order is None:                             # same reply whether it is missing or someone else's
            self.pending_question = None              # that question named an order we can't open
            return self._show_orders(orders, f"I couldn't find order {order_id} on your account.")

        self.current_order = order_id
        self.pending_question = None
        self.menu = []
        return self._answer(order, question or f"What is the current status of order {order_id}?", orders)

    # ---- replies ------------------------------------------------------------
    def _show_orders(self, orders: List[Dict[str, Any]], opening: str) -> str:
        """Offer the customer's open orders to choose from, or past ones if none are open."""
        if not orders:
            return f"{opening} I don't see any orders on your account, so there is nothing for me to look up yet."
        open_orders = [o for o in orders if o["order_status"] in OPEN_STATUSES]
        shown = open_orders or orders
        kind = "open" if open_orders else "recent"
        self.menu = [o["order_id"] for o in shown]
        lines = "\n".join(f"  {i}. {describe_order(o)}" for i, o in enumerate(shown, 1))
        title = f"here is your {kind} order" if len(shown) == 1 else f"here are your {kind} orders"
        return (f"{opening} Could you give me the order ID? Or choose from the list, {title}:\n\n{lines}\n\n"
                f"Reply with the number or the order ID.")

    def _order_context(self, order: Dict[str, Any]) -> str:
        """Full order record from the SQL agent, fetched again only if the database row has changed."""
        order_id, row = order["order_id"], tuple(order.values())
        cached = self.context_cache.get(order_id)
        if cached is None or cached[0] != row:
            self.context_cache[order_id] = (row, fetch_order_context(order_id))
        return self.context_cache[order_id][1]

    def _answer(self, order: Dict[str, Any], question: str, orders: List[Dict[str, Any]]) -> str:
        """SQL agent -> order_query_tool (facts) -> conversational reply -> output guardrail."""
        facts = order_query_tool.invoke({"query": question, "order_context": self._order_context(order)})
        needs_human = bool(re.search(r"ESCALATE:\W*yes", facts, re.I))
        facts = re.sub(r"[^\n]*ESCALATE:[^\n]*", "", facts, flags=re.I).strip()

        reply = write_reply(question, facts, self.history)
        if not output_is_safe(reply, self.cust_id, {o["order_id"] for o in orders}):
            return self._escalate(question)
        return f"{reply} {self._escalate(question)}" if needs_human else reply

    def _escalate(self, question: str) -> str:
        """Record a hand-over to a human agent."""
        self.escalations.append({"cust_id": self.cust_id, "order_id": self.current_order, "question": question})
        return "I've passed this to a customer support executive, who will get back to you shortly."
