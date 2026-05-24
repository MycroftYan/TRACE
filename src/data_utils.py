"""
Data loading and normalization utilities
"""
import json
import os
from typing import List, Dict, Tuple
import logging

logger = logging.getLogger(__name__)


def normalize_label(label: str, dataset: str) -> str:
    """
    Normalize label format to supports / refutes

    Args:
        label: Original label
        dataset: Dataset name (HOVER / FEVEROUS / SCIFACT)

    Returns:
        Normalized label (supports / refutes)
    """
    label = label.strip()

    if dataset.upper() == "HOVER":
        if label == "SUPPORTED":
            return "supports"
        elif label == "NOT_SUPPORTED":
            return "refutes"
        else:
            # May already be in lowercase format
            if label.lower() in ["supports", "refutes"]:
                return label.lower()
            else:
                raise ValueError(f"Unknown HOVER label: {label}")

    elif dataset.upper() == "FEVEROUS":
        if label == "SUPPORTS":
            return "supports"
        elif label == "REFUTES":
            return "refutes"
        elif label == "NOT ENOUGH INFO":
            return None  # Filter out
        else:
            # May already be in lowercase format
            if label.lower() in ["supports", "refutes"]:
                return label.lower()
            elif label.lower() == "not enough info":
                return None
            else:
                raise ValueError(f"Unknown FEVEROUS label: {label}")

    elif dataset.upper() == "SCIFACT":
        if label == "SUPPORT":
            return "supports"
        elif label == "CONTRADICT":
            return "refutes"
        elif label in {"NOT_ENOUGH_INFO", "NOT ENOUGH INFO"}:
            return None
        else:
            if label.lower() in ["supports", "refutes"]:
                return label.lower()
            elif label.lower() in ["not_enough_info", "not enough info"]:
                return None
            else:
                raise ValueError(f"Unknown SciFact label: {label}")

    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def load_hover_data(split: str = "dev", data_root: str = None) -> List[Dict]:
    """
    Load HOVER dataset

    Args:
        split: train / dev
        data_root: Data root directory

    Returns:
        List of data items, each element is a dict
    """
    if data_root is None:
        from config import DATA_ROOT
        data_root = DATA_ROOT

    file_path = os.path.join(data_root, "HOVER", "claims", f"{split}.json")

    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Normalize labels
    for item in data:
        if 'label' in item:
            normalized = normalize_label(item['label'], 'HOVER')
            item['label'] = normalized

        # Ensure uid field exists (some may use id)
        if 'uid' not in item and 'id' in item:
            item['uid'] = item['id']

    logger.info(f"Loaded {len(data)} samples from HOVER {split} set")
    return data


def load_feverous_data(split: str = "dev", data_root: str = None) -> List[Dict]:
    """
    Load FEVEROUS dataset, filtering out NOT ENOUGH INFO

    Args:
        split: train / dev
        data_root: Data root directory

    Returns:
        List of data items, each element is a dict
    """
    if data_root is None:
        from config import DATA_ROOT
        data_root = DATA_ROOT

    file_path = os.path.join(data_root, "FEVEROUS", "claims", f"{split}.json")

    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Normalize labels and filter
    filtered_data = []
    for item in data:
        if 'label' in item:
            normalized = normalize_label(item['label'], 'FEVEROUS')
            if normalized is not None:  # Filter out NOT ENOUGH INFO
                item['label'] = normalized
                filtered_data.append(item)

        # Ensure uid field exists
        if 'uid' not in item and 'id' in item:
            item['uid'] = str(item['id'])

    logger.info(f"Loaded {len(filtered_data)} samples (filtered from {len(data)}) from FEVEROUS {split} set")
    return filtered_data


def load_data(dataset: str, split: str = "dev", data_root: str = None) -> List[Dict]:
    """
    Unified data loading interface

    Args:
        dataset: HOVER / FEVEROUS / SCIFACT
        split: train / dev / test
        data_root: Data root directory

    Returns:
        List of data items
    """
    if dataset.upper() == "HOVER":
        return load_hover_data(split, data_root)
    elif dataset.upper() == "FEVEROUS":
        return load_feverous_data(split, data_root)
    elif dataset.upper() == "SCIFACT":
        return load_scifact_data(split, data_root)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def extract_gold_evidence_text(
    supporting_facts: List[Tuple[str, int]],
    doc_db
) -> str:
    """
    Extract gold evidence text from supporting_facts

    Args:
        supporting_facts: [[title, sent_idx], ...] format
        doc_db: Document database (used to retrieve actual text by title and sent_idx)

    Returns:
        Concatenated evidence text
    """
    evidence_texts = []

    for title, sent_idx in supporting_facts:
        try:
            # Retrieve document from database
            doc_text = doc_db.get_doc_text(f"{title}_0")
            if doc_text:
                sentences = doc_text.split('\n')
                if sent_idx < len(sentences):
                    evidence_texts.append(sentences[sent_idx])
                else:
                    logger.warning(f"Sentence index {sent_idx} out of range for {title}")
            else:
                logger.warning(f"Document {title} not found in database")
        except Exception as e:
            logger.error(f"Error extracting evidence from {title}:{sent_idx} - {e}")

    return '\n'.join(evidence_texts)


def load_scifact_corpus_map(data_root: str = None) -> Dict[str, Dict]:
    """
    Load SciFact corpus and return doc_id -> document content mapping
    """
    if data_root is None:
        from config import DATA_ROOT
        data_root = DATA_ROOT

    corpus_path = os.path.join(data_root, "SciFact", "corpus.jsonl")
    corpus_map: Dict[str, Dict] = {}

    with open(corpus_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            doc_id = str(item.get('doc_id', '')).strip()
            if not doc_id:
                continue
            corpus_map[doc_id] = {
                'title': item.get('title', ''),
                'abstract': item.get('abstract', []),
                'structured': item.get('structured', False)
            }

    logger.info(f"Loaded SciFact corpus: {len(corpus_map)} documents")
    return corpus_map


def _infer_scifact_label(evidence: Dict) -> str:
    """
    Infer label from SciFact evidence. Return None if missing.
    Priority: SUPPORT > CONTRADICT
    """
    if not evidence:
        return None

    has_support = False
    has_contradict = False
    for _, ev_list in evidence.items():
        for ev in ev_list or []:
            label = str(ev.get('label', '')).strip()
            if label == 'SUPPORT':
                has_support = True
            elif label == 'CONTRADICT':
                has_contradict = True

    if has_support:
        return 'supports'
    if has_contradict:
        return 'refutes'
    return None


def build_scifact_gold_texts(item: Dict, corpus_map: Dict[str, Dict]) -> List[Dict]:
    """
    Extract gold evidence text from SciFact evidence (entire abstract)
    Return: [{'doc_id': 'xxx', 'text': '...'}, ...]
    """
    evidence = item.get('evidence', {}) or {}
    gold_texts: List[Dict] = []
    seen_docs = set()

    for doc_id_raw in evidence.keys():
        doc_id = str(doc_id_raw)
        if doc_id in seen_docs:
            continue
        seen_docs.add(doc_id)

        doc = corpus_map.get(doc_id)
        if not doc:
            logger.warning(f"SciFact corpus missing doc_id={doc_id}")
            continue

        title = (doc.get('title') or '').strip()
        abstract = doc.get('abstract') or []
        abstract_text = ' '.join([s for s in abstract if s]).strip()
        full_text = ''
        if title and abstract_text:
            full_text = f"{title}. {abstract_text}"
        elif title:
            full_text = title
        else:
            full_text = abstract_text
        if full_text:
            gold_texts.append({
                'doc_id': doc_id,
                'text': full_text
            })

    return gold_texts


def load_scifact_data(split: str = "dev", data_root: str = None) -> List[Dict]:
    """
    Load SciFact dataset, filtering samples with empty evidence
    """
    if data_root is None:
        from config import DATA_ROOT
        data_root = DATA_ROOT

    file_path = os.path.join(data_root, "SciFact", f"claims_{split}.jsonl")

    corpus_map = load_scifact_corpus_map(data_root)

    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)

            evidence = item.get('evidence', {}) or {}
            label = _infer_scifact_label(evidence)
            if label is None:
                continue  # Filter samples with empty or unannotatable evidence

            item['label'] = label
            item['uid'] = str(item.get('id', ''))
            item['gold_evidence_texts'] = build_scifact_gold_texts(item, corpus_map)

            if not item['gold_evidence_texts']:
                # Filter samples without gold evidence text
                continue

            data.append(item)

    logger.info(f"Loaded {len(data)} samples from SciFact {split} set")
    return data


def save_results(results: List[Dict], output_path: str):
    """
    Save results in JSONL format

    Args:
        results: List of results
        output_path: Output file path
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')

    logger.info(f"Saved {len(results)} results to {output_path}")


def load_results(output_path: str) -> List[Dict]:
    """
    Load existing result file (for checkpoint resume)

    Args:
        output_path: Result file path

    Returns:
        List of results
    """
    if not os.path.exists(output_path):
        return []

    results = []
    with open(output_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))

    logger.info(f"Loaded {len(results)} existing results from {output_path}")
    return results
