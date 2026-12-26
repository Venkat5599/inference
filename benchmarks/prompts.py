"""Benchmark prompts, written for this repository. Two per workload.

The workloads differ in how much of the output repeats the prompt: a lot for code edits,
some for summaries, hardly any for open chat.
"""

_CART = """
class Cart:
    def __init__(self, currency):
        self.currency = currency
        self.items = {}

    def add(self, sku, price, quantity=1):
        if quantity < 1:
            raise ValueError("quantity must be positive")
        if sku in self.items:
            old_price, old_quantity = self.items[sku]
            self.items[sku] = (old_price, old_quantity + quantity)
        else:
            self.items[sku] = (price, quantity)

    def remove(self, sku):
        if sku not in self.items:
            raise KeyError(sku)
        del self.items[sku]

    def total(self):
        result = 0
        for price, quantity in self.items.values():
            result += price * quantity
        return result
"""

_LOG = """
def parse_line(line):
    parts = line.strip().split(" ", 2)
    if len(parts) != 3:
        return None
    timestamp, level, message = parts
    return {"timestamp": timestamp, "level": level, "message": message}


def count_levels(path):
    counts = {}
    with open(path) as handle:
        for line in handle:
            record = parse_line(line)
            if record is None:
                continue
            level = record["level"]
            counts[level] = counts.get(level, 0) + 1
    return counts
"""

_BRIDGE = """
The town council voted on Tuesday to replace the Alder Street bridge, which has carried traffic
over the Senn river since 1931. Engineers found in March that two of the four concrete piers had
lost almost a third of their thickness to erosion. The bridge has been limited to vehicles under
three tonnes since then, and buses have taken a detour that adds eleven minutes to each trip.
The new bridge will have a single steel span, so no pier will stand in the water. It will also have
a separate lane for bicycles, which the old bridge lacks. Work starts in September and should take
fourteen months. The council will pay for a third of the cost and the regional government for the
rest. Shop owners on Alder Street asked for the work to be delayed until after the winter holidays,
but the engineers advised against leaving the old piers through another season of floods.
"""

_BATTERY = """
Our team tested whether charging delivery vans more slowly would make their batteries last longer.
Forty vans were split into two groups for eighteen months. The first group charged at full power as
soon as each van returned to the depot. The second group charged at one third of that power and
started after midnight. At the end, batteries in the first group had lost nine percent of their
capacity and batteries in the second group had lost six percent. The slower group also cost less to
charge, because electricity is cheaper at night. There was one drawback: on five nights a van in the
second group was not full by morning, and its route had to be given to another driver. We recommend
slow charging for all vans except the six that run the longest routes, which should keep charging at
full power.
"""

PROMPTS: dict[str, list[str]] = {
    "code": [
        "Add type hints to every method of this class. Reply with the full code only.\n" + _CART,
        "Rename `counts` to `totals` in this code. Reply with the full code only.\n" + _LOG,
    ],
    "summary": [
        "Summarise this article in one paragraph.\n" + _BRIDGE,
        "Summarise this report in one paragraph, including its recommendation.\n" + _BATTERY,
    ],
    "chat": [
        "What should I think about before adopting a dog while living in a small flat?",
        "Explain to a teenager why the sky is blue but sunsets are red.",
    ],
}
