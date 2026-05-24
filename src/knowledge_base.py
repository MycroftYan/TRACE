"""
Historical knowledge base: stores and retrieves knowledge in triple format
"""
from typing import List, Dict, Optional


class KnowledgeBase:
    """
    Historical knowledge base that stores knowledge acquired during sub-claim processing

    triples: list of knowledge triples
    symbol_map: mapping from symbols to entity candidate values (multi-valued + with descriptors)
        format: {
            "D1": {"desc": "director", "values": ["Christopher Nolan"], "source": "C1"},
            "U1": {"desc": "university", "values": ["Harvard", "Columbia"], "source": "C2"},
        }
    """

    def __init__(self):
        self.triples: List[Dict] = []
        self.symbol_map: Dict[str, Dict] = {}

    def add(
        self,
        subject: str,
        relation: str,
        obj: str,
        source_subclaim: str = "unknown",
        confidence: str = "medium"
    ):
        """Add a knowledge triple"""
        triple = {
            'subject': subject,
            'relation': relation,
            'object': obj,
            'source': source_subclaim,
            'confidence': confidence
        }
        self.triples.append(triple)

    def query(self, keyword: Optional[str] = None) -> List[Dict]:
        """Query the knowledge base; keyword matches subject/object"""
        if keyword is None:
            return self.triples
        keyword_lower = keyword.lower()
        return [t for t in self.triples
                if keyword_lower in t['subject'].lower()
                or keyword_lower in t['object'].lower()]

    def to_prompt_string(self) -> str:
        """Serialize knowledge base to text format usable in prompts"""
        if not self.triples:
            return "(Knowledge base is empty)"
        lines = []
        for t in self.triples:
            lines.append(
                f"[source: {t['source']}] ({t['subject']}, {t['relation']}, {t['object']}) "
                f"[confidence: {t['confidence']}]"
            )
        return "\n".join(lines)

    # ================ Symbol Mapping (multi-valued) ================

    def set_symbol(self, symbol: str, value: str, desc: str = "", source: str = ""):
        """
        Append a candidate value to symbol mapping (automatically deduplicates),
        and write a traceable symbol knowledge item.

        Args:
            symbol: symbol character, e.g., "D1"
            value:  candidate entity value, e.g., "Christopher Nolan"
            desc:   descriptor, e.g., "director" (not overwritten after first setting)
            source: source sub-claim, e.g., "C1"
        """
        if symbol not in self.symbol_map:
            self.symbol_map[symbol] = {"desc": desc, "values": [], "source": source}
        entry = self.symbol_map[symbol]
        # deduplication (case-insensitive)
        is_new = bool(value and value.lower() not in [v.lower() for v in entry["values"]])
        if is_new:
            entry["values"].append(value)
        # supplement descriptor (if previously empty)
        if desc and not entry["desc"]:
            entry["desc"] = desc

        # write symbol-corresponding answer knowledge (for future audit and LLM awareness)
        if is_new:
            rel = f"symbol_{symbol}_candidate"
            self.add(
                subject=f"[{symbol}]",
                relation=rel,
                obj=value,
                source_subclaim=source or "unknown",
                confidence="medium"
            )

    def get_symbol(self, symbol: str) -> Optional[Dict]:
        """
        Get complete information for a symbol.
        Returns: {"desc": "director", "values": ["Christopher Nolan"], "source": "C1"} or None
        """
        return self.symbol_map.get(symbol)

    def get_symbol_values(self, symbol: str) -> List[str]:
        """Get list of candidate values for a symbol (convenience method)"""
        entry = self.symbol_map.get(symbol)
        return entry["values"] if entry else []

    def get_symbol_desc(self, symbol: str) -> str:
        """Get descriptor for a symbol"""
        entry = self.symbol_map.get(symbol)
        return entry["desc"] if entry else ""

    def get_all_symbols(self) -> Dict[str, Dict]:
        """Return a copy of all symbol mappings"""
        return dict(self.symbol_map)

    def symbol_prompt_string(self) -> str:
        """
        Generate symbol information text for use by Contextualizer LLM.
        Example output:
          [director D1]: Christopher Nolan  (from C1)
          [university U1]: Harvard, Columbia  (from C2)
        """
        if not self.symbol_map:
            return "(No symbols resolved yet)"
        lines = []
        for sym, entry in self.symbol_map.items():
            desc = entry.get("desc", "")
            values = entry.get("values", [])
            source = entry.get("source", "")
            label = f"[{desc} {sym}]" if desc else f"[{sym}]"
            vals_str = ", ".join(values) if values else "(no value yet)"
            lines.append(f"{label}: {vals_str}  (from {source})")
        return "\n".join(lines)

    def clear(self):
        """Clear knowledge base (called before processing each main claim)"""
        self.triples = []
        self.symbol_map = {}

    def __len__(self):
        return len(self.triples)

    def __repr__(self):
        return f"KnowledgeBase(triples={len(self.triples)}, symbols={len(self.symbol_map)})"
