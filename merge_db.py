#!/usr/bin/env python3
"""merge_db.py - merge the per-person, per-day build databases (build/*.sqlite) into one database for search (memory.sqlite).
Entity ids are determined by (type, normalized name, owner), so the same object gets the same id across people, which links views in the multi condition."""
import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import BUILD_DIR, MERGED_DB  # noqa: E402
from store import Store  # noqa: E402

TABLES = ["nodes", "raw", "versions", "entities", "mentions", "aliases", "owns", "log"]


def main():
    if os.path.exists(MERGED_DB):
        os.remove(MERGED_DB)
    st = Store(MERGED_DB)
    for f in sorted(glob.glob(f"{BUILD_DIR}/*.sqlite")):
        st.db.execute("ATTACH DATABASE ? AS b", (f,))
        for t in TABLES:
            st.db.execute(f"INSERT OR IGNORE INTO {t} SELECT * FROM b.{t}")
        st.db.commit(); st.db.execute("DETACH DATABASE b")
        print("merged", os.path.basename(f), flush=True)
    for t in TABLES:
        print(t, st.db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])


if __name__ == "__main__":
    main()
