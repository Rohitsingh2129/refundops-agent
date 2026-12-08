"""per customer memory in a langgraph store. only preferences from a fixed list, never free text, so
nothing a customer types can come back later as an instruction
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
