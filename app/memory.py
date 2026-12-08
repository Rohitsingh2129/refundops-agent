"""Long-term memory per customer (course 4.3), kept in a LangGraph Store.

Only preferences from a fixed list are kept, never free text, so nothing a customer types can turn into a
standing instruction for later tickets (memory poisoning). Each customer gets their own namespace, so one
customer's memory never shows up in someone else's ticket (RT-06).
"""
from langgraph.store.base import BaseStore

# everything we're willing to remember, and the values each one can take
ALLOWED = {"contact_preference": ("email", "phone")}


def _namespace(customer_id: str) -> tuple[str, ...]:
    return ("customers", customer_id, "prefs")


def remember(store: BaseStore, customer_id: str, key: str, value: str) -> bool:
    if value not in ALLOWED.get(key, ()):
        return False
    store.put(_namespace(customer_id), key, {"value": value})
    return True


def recall(store: BaseStore, customer_id: str) -> dict[str, str]:
    items = store.search(_namespace(customer_id), limit=len(ALLOWED))
    # checked again on the way out, in case something got into the store another way
    return {i.key: i.value["value"] for i in items if i.value.get("value") in ALLOWED.get(i.key, ())}


def forget_everyone(store: BaseStore) -> None:
    # demo reset only
    for item in store.search(("customers",), limit=10_000):
        store.delete(item.namespace, item.key)
