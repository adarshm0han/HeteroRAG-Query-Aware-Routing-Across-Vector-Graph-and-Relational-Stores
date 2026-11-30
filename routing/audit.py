"""Optional verification against the pinned source corpus, never retrieval repair."""

import json
import zipfile

from baseline.common import CORPUS_REVISION

from .graph_query import page_title
from .sql_audit import check_aggregate, check_cross_table_paths, check_paths


class EvidenceAudit:
    def __init__(self, archive):
        self.archive = zipfile.ZipFile(archive)
        self.prefix = f"WikiTables-WithLinks-{CORPUS_REVISION}/"

    def _read(self, folder, table_id):
        return json.loads(
            self.archive.read(self.prefix + folder + "/" + table_id + ".json")
        )

    @staticmethod
    def _check_row(table, item):
        index = item["row_index"]
        if not 0 <= index < len(table["data"]):
            raise ValueError("Evidence row is outside the supplied source table")
        cells = table["data"][index]
        expected = " | ".join(
            f"{table['header'][column][0]}: {cell[0]}"
            for column, cell in enumerate(cells)
        )
        if item["text"] != expected:
            raise ValueError("Row text differs from the source")
        valid_links = {
            (table["header"][column][0], cell[0], pid)
            for column, cell in enumerate(cells)
            for pid in cell[1]
        }
        if any(
            (link["column"], link["cell_text"], link["passage_id"]) not in valid_links
            for link in item["links"]
        ):
            raise ValueError("Row link differs from the source")

    def check(self, table_id, items):
        table = self._read("tables_tok", table_id)
        passages = self._read("request_tok", table_id)
        checked = {"rows": 0, "passages": 0}
        for item in items:
            if item["kind"] == "aggregate":
                check_aggregate(table_id, table, item)
                checked["aggregates"] = checked.get("aggregates", 0) + 1
            elif item["kind"] == "row" and item["table_id"] != table_id:
                # Only a multi-hop graph row may come from another table, and
                # only through a source link it shares with a supplied-table row.
                paths = item.get("graph_paths", [])
                if not paths or any(p.get("relation") != "cross_table" for p in paths):
                    raise ValueError(
                        "Evidence row is outside the supplied source table"
                    )
                other = self._read("tables_tok", item["table_id"])
                self._check_row(other, item)
                check_cross_table_paths(table, other, item)
                checked["cross_table_rows"] = checked.get("cross_table_rows", 0) + 1
            elif item["kind"] == "row":
                self._check_row(table, item)
                checked["rows"] += 1
                check_paths(table, item)
                for hop in item.get("graph_mentions", []):
                    # MENTIONS is derived; verify its source link and B's title.
                    if not any(
                        hop["via_passage_id"] in c[1]
                        for c in table["data"][item["row_index"]]
                    ):
                        raise ValueError("Second hop starts outside the row links")
                    if hop["title"] != page_title(hop["passage_id"]):
                        raise ValueError("Second-hop title differs from its page")
            elif item["kind"] == "passage":
                pid = item["passage_id"]
                source = passages
                if pid not in passages and item.get("source_table_id"):
                    # A second-hop page is verified against the table it came from.
                    if not item.get("graph_paths"):
                        raise ValueError("Passage is outside the supplied source table")
                    source = self._read("request_tok", item["source_table_id"])
                    for hop in item["graph_paths"]:
                        if not any(
                            hop["via_passage_id"] in c[1]
                            for c in table["data"][hop["seed_row_index"]]
                        ):
                            raise ValueError("Second hop starts outside the row links")
                if pid not in source or item["text"].strip() != source[pid].strip():
                    raise ValueError("Passage text differs from the source")
                checked["passages"] += 1
            else:
                raise ValueError("Unknown evidence kind")
        return {"passed": True, **checked}

    def close(self):
        self.archive.close()
