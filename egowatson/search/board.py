"""board.py - the evidence board. Every item is a 30-second node {node, note}; nodes are never duplicated; items are always shown in time order.
Two display forms:
  - short(): for search calls - time + note ("Evidence collected so far" in the expand and assess calls)
  - full():  for the answer step - time + 30-second summary (version visible at the query time) + original records (with times) + note
"""
from egowatson.search.expand_hier import raw_lines


class Board:
    def __init__(self, mv):
        self.mv = mv
        self.items = []                     # [{node, note, source}]

    def nodes(self):
        return {x["node"] for x in self.items}

    def add(self, node, note, source):
        """Add the node if it is new and return True. source = where it came from (anchor / flow / hier), for logging."""
        if node in self.nodes():
            return False
        self.items.append({"node": node, "note": note, "source": source})
        return True

    def keep(self, labels):
        """Re-anchoring: keep only the items chosen by label (e#)."""
        lab = self.labels()
        kept = {lab[l] for l in labels if l in lab}
        self.items = [x for x in self.items if x["node"] in kept]

    def sorted(self):
        return sorted(self.items, key=lambda x: self.mv.st.node(x["node"])["t_start"])

    def labels(self):
        return {f"e{i}": x["node"] for i, x in enumerate(self.sorted(), 1)}

    def as_list(self):
        return [{"node": x["node"], "note": x["note"]} for x in self.sorted()]

    def short(self):
        if not self.items:
            return "(empty)"
        return "\n".join(f"e{i} {self.mv.tag(x['node'])} {x['note']}" for i, x in enumerate(self.sorted(), 1))

    def full(self):
        if not self.items:
            return "(no evidence found)"
        out = []
        for x in self.sorted():
            nid = x["node"]
            out.append("\n".join([f"{self.mv.tag(nid)} {self.mv.summary(nid)}", f"  note: {x['note']}"]
                                 + raw_lines(self.mv, nid, self.mv.st.node(nid)["view"])))
        return "\n\n".join(out)
