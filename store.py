"""store.py - SQLite storage schema and queries for the baseline's memory.

Tables
  nodes(id, view, level, day, start, end, t_start, t_end, parent)        caption nodes (30 seconds to a day), id = "<view>|<level>|<day>|<HH:MM:SS>"
  raw(rid, node, view, day, kind, speaker, start, end, t0, t1, key, text)  original records (corpus blocks) -> 30-second node, rid = "<kind>:<key>"
  versions(node, created_at, text, how)                                   versions of a node (created_at = end time, in seconds, of the span that triggered the version)
  entities(id, type, name, owner)                                         entities (people, objects, places), id = type|normalized name|owner
  mentions(node, created_at, entity, lines)                               30-second node version <-> entity (lines = rids of supporting records, JSON)
  aliases(old, new, owner, node, created_at)                              names changed by specify or merge during refinement
  owns(entity, owner, node, cue, created_at)                              object ownership claims (supporting node, cue, time)
  done(event)                                                             build progress log (for resuming)
Visibility: at query time q, only rows with created_at <= q, and for each node the latest version.
"""
import json, sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS nodes (id TEXT PRIMARY KEY, view TEXT, level TEXT, day TEXT, start TEXT, end TEXT, t_start REAL, t_end REAL, parent TEXT);
CREATE TABLE IF NOT EXISTS raw (rid TEXT PRIMARY KEY, node TEXT, view TEXT, day TEXT, kind TEXT, speaker TEXT, start TEXT, end TEXT, t0 REAL, t1 REAL, key TEXT, text TEXT);
CREATE TABLE IF NOT EXISTS versions (node TEXT, created_at REAL, text TEXT, how TEXT, PRIMARY KEY (node, created_at));
CREATE TABLE IF NOT EXISTS entities (id TEXT PRIMARY KEY, type TEXT, name TEXT, owner TEXT);
CREATE TABLE IF NOT EXISTS mentions (node TEXT, created_at REAL, entity TEXT, lines TEXT, PRIMARY KEY (node, created_at, entity));
CREATE TABLE IF NOT EXISTS aliases (old TEXT, new TEXT, owner TEXT, node TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS owns (entity TEXT, owner TEXT, node TEXT, cue TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS done (event TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS log (node TEXT, created_at REAL, what TEXT, data TEXT);
CREATE INDEX IF NOT EXISTS i_nodes_lv ON nodes(view, level, t_start);
CREATE INDEX IF NOT EXISTS i_nodes_parent ON nodes(parent);
CREATE INDEX IF NOT EXISTS i_raw_node ON raw(node);
CREATE INDEX IF NOT EXISTS i_mentions_entity ON mentions(entity, created_at);
"""


class Store:
    def __init__(self, path):
        self.db = sqlite3.connect(path, timeout=120)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    # ---------------- write
    def add_node(self, n):
        self.db.execute("INSERT OR IGNORE INTO nodes VALUES (?,?,?,?,?,?,?,?,?)",
                        (n["id"], n["view"], n["level"], n["day"], n["start"], n["end"], n["t_start"], n["t_end"], n["parent"]))

    def add_raw(self, r):
        self.db.execute("INSERT OR IGNORE INTO raw VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (r["rid"], r["node"], r["view"], r["day"], r["kind"], r.get("speaker"), r["start"], r["end"], r["t0"], r["t1"], r["key"], r["text"]))

    def add_version(self, node, created_at, text, how):
        self.db.execute("INSERT OR REPLACE INTO versions VALUES (?,?,?,?)", (node, created_at, text, how))

    def clear_entities(self, node, created_at):
        """When a (node, time) version is rewritten, delete its previous entity records (if creation and editing share a time, the edited version overwrites)."""
        self.db.execute("DELETE FROM mentions WHERE node=? AND created_at=?", (node, created_at))
        self.db.execute("DELETE FROM owns WHERE node=? AND created_at=?", (node, created_at))
        self.db.execute("DELETE FROM aliases WHERE node=? AND created_at=?", (node, created_at))

    def add_entity(self, eid, typ, name, owner):
        self.db.execute("INSERT OR IGNORE INTO entities VALUES (?,?,?,?)", (eid, typ, name, owner))

    def add_mention(self, node, created_at, eid, lines):
        self.db.execute("INSERT OR REPLACE INTO mentions VALUES (?,?,?,?)", (node, created_at, eid, json.dumps(lines)))

    def add_alias(self, old, new, owner, node, created_at):
        self.db.execute("INSERT INTO aliases VALUES (?,?,?,?,?)", (old, new, owner, node, created_at))

    def add_own(self, eid, owner, node, cue, created_at):
        self.db.execute("INSERT INTO owns VALUES (?,?,?,?,?)", (eid, owner, node, cue, created_at))

    def mark_done(self, event):
        self.db.execute("INSERT OR IGNORE INTO done VALUES (?)", (event,))
        self.db.commit()

    def is_done(self, event):
        return self.db.execute("SELECT 1 FROM done WHERE event=?", (event,)).fetchone() is not None

    # ---------------- read (q = query time in seconds; None = no limit, i.e. "latest so far" during the build)
    def version(self, node, q=None):
        """Visible version of a node (latest with created_at <= q) -> (text, created_at) or None."""
        sql = "SELECT text, created_at FROM versions WHERE node=?" + (" AND created_at<=?" if q is not None else "") + " ORDER BY created_at DESC LIMIT 1"
        return self.db.execute(sql, (node, q) if q is not None else (node,)).fetchone()

    def node(self, nid):
        r = self.db.execute("SELECT id, view, level, day, start, end, t_start, t_end, parent FROM nodes WHERE id=?", (nid,)).fetchone()
        return dict(zip(["id", "view", "level", "day", "start", "end", "t_start", "t_end", "parent"], r)) if r else None

    def children(self, nid):
        return [r[0] for r in self.db.execute("SELECT id FROM nodes WHERE parent=? ORDER BY t_start", (nid,))]

    def raw_lines(self, nid):
        return [dict(zip(["rid", "kind", "speaker", "start", "end", "t0", "t1", "text"], r)) for r in
                self.db.execute("SELECT rid, kind, speaker, start, end, t0, t1, text FROM raw WHERE node=? ORDER BY t0, kind", (nid,))]

    def neighbor(self, nid, direction):
        """Previous (-1) / next (+1) node id of the same person at the same level."""
        n = self.node(nid)
        op, order = (">", "ASC") if direction > 0 else ("<", "DESC")
        r = self.db.execute(f"SELECT id FROM nodes WHERE view=? AND level=? AND t_start {op} ? ORDER BY t_start {order} LIMIT 1",
                            (n["view"], n["level"], n["t_start"])).fetchone()
        return r[0] if r else None

    def objects_of(self, node, q=None):
        """Entities linked to the visible version of a 30-second node [{entity, type, name, owner, lines}]."""
        v = self.version(node, q)
        if not v:
            return []
        rows = self.db.execute("SELECT e.id, e.type, e.name, e.owner, m.lines FROM mentions m JOIN entities e ON e.id=m.entity "
                               "WHERE m.node=? AND m.created_at=?", (node, v[1])).fetchall()
        out = []
        for a, b, c, d, e in rows:
            cue = self.db.execute("SELECT cue FROM owns WHERE entity=? AND node=? AND created_at<=? ORDER BY created_at DESC LIMIT 1",
                                  (a, node, v[1])).fetchone() if d else None
            out.append({"entity": a, "type": b, "name": c, "owner": d, "cue": cue[0] if cue else None, "lines": json.loads(e)})
        return out

    def log(self, node, created_at, what, data):
        self.db.execute("INSERT INTO log VALUES (?,?,?,?)", (node, created_at, what, json.dumps(data, ensure_ascii=False)))

    def commit(self):
        self.db.commit()
