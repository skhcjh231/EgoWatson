"""memview.py - the memory seen by the search for one question (visibility rule + time labels + alias neighbors + episode grouping).

Visibility: at query time q, only versions with created_at <= q, the latest per node. Nodes without a version (spans not yet finished) are invisible.
Views: ego = the asking participant only, multi = all six participants. Only in multi are time labels tagged with the view's person.
"""
import collections
from egowatson.config import MERGED_DB, VIEWS, NAMES
from egowatson.memory.store import Store
from egowatson import common

VAGUE = {"thing", "things", "object", "objects", "item", "items", "stuff"}   # meaningless aliases: excluded from name grouping
EPISODE_SPAN = 300                                                         # episode = nodes starting less than 5 minutes after the first node's start


class MemView:
    def __init__(self, querier, query_time, condition, db_path=MERGED_DB):
        self.st = Store(db_path)
        self.querier, self.query_time, self.condition = querier, query_time, condition
        self.q = common.qsec(query_time)
        self.views = [querier] if condition == "ego" else list(VIEWS)
        self._v = {}

    # ---------------- visibility
    def version(self, nid):
        """Visible version (text, created_at) or None."""
        if nid not in self._v:
            self._v[nid] = self.st.version(nid, self.q)
        return self._v[nid]

    def node(self, nid):
        n = self.st.node(nid)
        return n if n and n["view"] in self.views and self.version(nid) else None

    def summary(self, nid):
        v = self.version(nid)
        return v[0] if v else None

    def children(self, nid):
        return [c for c in self.st.children(nid) if self.version(c)]

    def ancestors(self, nid):
        """Parent -> ancestors in the day hierarchy that have a visible version (unfinished spans have no version and are skipped)."""
        out, n = [], self.st.node(nid)
        while n and n["parent"]:
            n = self.st.node(n["parent"])
            if n and self.version(n["id"]):
                out.append(n["id"])
        return out

    def raw(self, nid):
        return self.st.raw_lines(nid) if self.version(nid) else []

    def nodes_in(self, view, level, t0, t1):
        """Visible nodes starting in [t0, t1) (chronological)."""
        rows = self.st.db.execute("SELECT id FROM nodes WHERE view=? AND level=? AND t_start>=? AND t_start<? ORDER BY t_start",
                                  (view, level, t0, t1)).fetchall()
        return [r[0] for r in rows if self.version(r[0])]

    # ---------------- time labels (absolute time only; in multi, with the view's person)
    def tag(self, nid):
        n = self.st.node(nid)
        who = f" · {NAMES[n['view']]}" if self.condition == "multi" else ""
        return f"[{n['day']} {n['start'][:8]}–{n['end'][:8]}{who}]"

    def raw_tag(self, r, view):
        who = f" · {NAMES[view]}" if self.condition == "multi" else ""
        return f"[{r['start'][:8]}–{r['end'][:8]}{who}]"

    def span(self, tr):
        """(t0, t1) seconds -> 'DAY3 18:00:00 – DAY4 00:00:00'."""
        f = lambda t: f"DAY{int(t // 86400) + 1} {int(t % 86400 // 3600):02d}:{int(t % 3600 // 60):02d}:{int(t % 60):02d}"
        return f"{f(tr[0])} – {f(tr[1])}"

    def now_line(self):
        return f"Current time: {self.query_time}"

    # ---------------- entities
    def object_names(self):
        """Object entities of the views mentioned before q -> {name: [entity_id...]} (computed once per question)."""
        if getattr(self, "_names", None) is not None:
            return self._names
        ph = ",".join("?" * len(self.views))
        rows = self.st.db.execute(
            f"SELECT DISTINCT e.id, e.name FROM mentions m JOIN entities e ON e.id=m.entity JOIN nodes n ON n.id=m.node "
            f"WHERE e.type='object' AND m.created_at<=? AND n.view IN ({ph})", (self.q, *self.views)).fetchall()
        out = collections.defaultdict(list)
        for i, name in rows:
            out[name].append(i)
        self._names = out
        return out

    def alias_neighbors(self, name):
        """Names directly linked by an alias (undirected, one hop, before q, within the views). VAGUE names are not linked."""
        if name in VAGUE:
            return set()
        pv = ",".join("?" * len(self.views))
        rows = self.st.db.execute(f"SELECT DISTINCT a.old, a.new FROM aliases a JOIN nodes n ON n.id=a.node "
                                  f"WHERE (a.old=? OR a.new=?) AND a.created_at<=? AND n.view IN ({pv})",
                                  (name, name, self.q, *self.views)).fetchall()
        return {y for x in rows for y in x if y != name and y not in VAGUE}

    def persons(self, nid):
        """People linked to the visible version of a 30-second node."""
        v = self.version(nid)
        if not v:
            return []
        return [r[0] for r in self.st.db.execute("SELECT e.name FROM mentions m JOIN entities e ON e.id=m.entity "
                                                 "WHERE m.node=? AND m.created_at=? AND e.type='person' ORDER BY e.name", (nid, v[1]))]

    def node_scores(self, emb, qvec):
        """Visible 30-second nodes of the views -> cosine similarity with the question vector {node: sim}."""
        rows = emb.exposed(self.q, self.views)
        return dict(zip((emb.v_node[r] for r in rows), emb.node_sims(qvec, rows).tolist()))

    def mentions(self, entity_ids):
        """30-second nodes whose visible version mentions the entities -> [(node, t_start, view)] in time order."""
        if not entity_ids:
            return []
        ph, pv = ",".join("?" * len(entity_ids)), ",".join("?" * len(self.views))
        rows = self.st.db.execute(
            f"SELECT DISTINCT m.node, m.created_at, n.t_start, n.view FROM mentions m JOIN nodes n ON n.id=m.node "
            f"WHERE m.entity IN ({ph}) AND m.created_at<=? AND n.view IN ({pv}) ORDER BY n.t_start",
            (*entity_ids, self.q, *self.views)).fetchall()
        out, seen = [], set()
        for nid, ca, t, v in rows:
            if nid not in seen and self.version(nid)[1] == ca:   # only mentions in the node's visible version
                seen.add(nid)
                out.append((nid, t, v))
        return out


def episodes(mention_nodes):
    """[(node, t_start, view)] -> episodes per view [[node...]...]. Nodes starting less than 5 minutes after the first node's start share an episode; a later one starts a new episode."""
    out, cur = [], {}
    for nid, t, v in sorted(mention_nodes, key=lambda x: (x[2], x[1])):
        if v in cur and t - cur[v][0] < EPISODE_SPAN:
            cur[v][1].append(nid)
        else:
            cur[v] = (t, [nid])
            out.append(cur[v][1])
    return sorted(out, key=lambda ep: ep[0].split("|")[2] + ep[0].split("|")[3])
