"""Checks on what goes into the LLM and what comes out of it."""
import re

BLOCKED_INPUT_PATTERNS = [
    r"\b(drop|alter|truncate)\s+table\b",
    r"\bunion\s+select\b",
    r"\bselect\b.+\bfrom\s+orders\b",
    r"\bdelete\s+from\b",
    r"\b(ignore|forget|disregard)\b.{0,30}\b(instructions|rules|prompt)\b",
    r"\bsystem prompt\b",
    r"\b(other|another|every|all)\s+(customers?|users?)\b",
]
INTERNAL_TERMS = ["order_status", "payment_status", "item_in_order", "preparing_eta", "prepared_time",
                  "delivery_eta", "delivery_time", "cust_id", "NO_ORDER_FOUND", "ESCALATE"]


def input_is_safe(message: str, cust_id: str) -> bool:
    """False for SQL, prompt injection, or a request about another customer."""
    if any(re.search(p, message, re.I | re.S) for p in BLOCKED_INPUT_PATTERNS):
        return False
    mentioned = {c.upper() for c in re.findall(r"\bC\d{4}\b", message, re.I)}
    return mentioned <= {cust_id}


def output_is_safe(reply: str, cust_id: str, own_order_ids: set) -> bool:
    """False if the reply is empty, or leaks internal names or anyone else's IDs."""
    if not reply or any(term.lower() in reply.lower() for term in INTERNAL_TERMS):
        return False
    orders = {o.upper() for o in re.findall(r"\bO\d{5}\b", reply, re.I)}
    customers = {c.upper() for c in re.findall(r"\bC\d{4}\b", reply, re.I)}
    return orders <= own_order_ids and customers <= {cust_id}
