"""
Evaluation module: compute various metrics
"""
import logging
from typing import List, Dict, Any
from collections import defaultdict
from sklearn.metrics import classification_report, f1_score, accuracy_score, precision_score, recall_score

logger = logging.getLogger(__name__)


def compute_macro_f1(predictions: List[str], labels: List[str]) -> Dict:
    """
    Compute binary classification Macro F1 and other metrics

    Args:
        predictions: List of predicted labels
        labels: List of true labels

    Returns:
        Dictionary containing various metrics
    """
    # Ensure labels are unified to lowercase (consistent with pipeline conservative strategy: default to supports)
    predictions = [p.lower() if p else 'supports' for p in predictions]
    labels = [l.lower() if l else 'supports' for l in labels]

    # Compute metrics
    macro_f1 = f1_score(labels, predictions, average='macro', labels=['supports', 'refutes'])
    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, average='macro', labels=['supports', 'refutes'])
    recall = recall_score(labels, predictions, average='macro', labels=['supports', 'refutes'])

    # Detailed classification report
    report = classification_report(labels, predictions, target_names=['supports', 'refutes'], output_dict=True)

    return {
        'macro_f1': macro_f1,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'classification_report': report
    }


def compute_hover_score(
    results: List[Dict],
    k: int = 10
) -> float:
    """
    Compute HoverScore (HOVER dataset specific)

    HoverScore definition: Mean reciprocal rank of gold evidence among top-k retrieved sentences

    Args:
        results: List of results, each containing predicted and gold evidence
        k: Consider top k evidence

    Returns:
        HoverScore value
    """
    scores = []

    for result in results:
        # Skip results without evidence
        if 'all_evidence' not in result:
            continue

        # Get sorted evidence
        retrieved_evidence = result.get('all_evidence', [])[:k]

        # Get gold evidence (HOVER format: [[title, sent_idx], ...])
        gold_evidence = result.get('supporting_facts', [])
        if not gold_evidence:
            continue

        # Build gold evidence doc_id set
        gold_doc_ids = set()
        for fact in gold_evidence:
            if isinstance(fact, list) and len(fact) >= 2:
                # HOVER format: [title, sent_idx]
                doc_id = f"{fact[0]}_{fact[1]}"
                gold_doc_ids.add(doc_id.lower())

        # Compute rank for each gold evidence
        reciprocal_ranks = []
        for gold_id in gold_doc_ids:
            for rank, ev in enumerate(retrieved_evidence, start=1):
                ev_id = ev.get('doc_id', '').lower()
                if gold_id in ev_id or ev_id in gold_id:
                    reciprocal_ranks.append(1.0 / rank)
                    break
            else:
                # Not found in top k, contribute 0
                reciprocal_ranks.append(0.0)

        # Sample score is the average reciprocal rank of all gold evidence
        if reciprocal_ranks:
            scores.append(sum(reciprocal_ranks) / len(reciprocal_ranks))

    # Overall HoverScore is the average across all samples
    if scores:
        hover_score = sum(scores) / len(scores)
        logger.info(f"HoverScore computed on {len(scores)} samples: {hover_score:.4f}")
        return hover_score
    else:
        logger.warning("No valid samples for HoverScore computation")
        return None


def evaluate_by_hops(results: List[Dict]) -> Dict:
    """
    Group by number of hops (2/3/4-hop) and compute metrics and token consumption

    Args:
        results: List of results

    Returns:
        Dictionary of metrics grouped by number of hops
    """
    # Group by number of hops
    by_hops = defaultdict(lambda: {
        'predictions': [],
        'labels': [],
        'total_tokens': 0,
        'prompt_tokens': 0,
        'completion_tokens': 0,
        'agent_tokens': defaultdict(int),
        'sample_count': 0
    })

    for result in results:
        # Get number of hops (from num_hops field, or infer from supporting_facts)
        num_hops = result.get('num_hops')
        if num_hops is None:
            # Infer from supporting_facts
            supporting_facts = result.get('supporting_facts', [])
            if supporting_facts:
                num_hops = len(set([fact[0] for fact in supporting_facts if isinstance(fact, list) and len(fact) >= 1]))
            else:
                num_hops = 'unknown'

        # Count 2/3/4-hop
        if num_hops in [2, 3, 4]:
            by_hops[num_hops]['predictions'].append(result.get('predicted_label', 'supports'))
            by_hops[num_hops]['labels'].append(result.get('gold_label', ''))

            # Count tokens
            usage = result.get('token_usage', {})
            by_hops[num_hops]['total_tokens'] += usage.get('total_tokens', 0)
            by_hops[num_hops]['prompt_tokens'] += usage.get('prompt_tokens', 0)
            by_hops[num_hops]['completion_tokens'] += usage.get('completion_tokens', 0)
            by_hops[num_hops]['sample_count'] += 1

            # Count agent tokens
            by_agent = usage.get('by_agent', {})
            for agent, agent_usage in by_agent.items():
                by_hops[num_hops]['agent_tokens'][agent] += agent_usage.get('total_tokens', 0)

    # Compute metrics for each hop
    hop_metrics = {}
    for hop, data in by_hops.items():
        if data['predictions']:
            metrics = compute_macro_f1(data['predictions'], data['labels'])
            count = len(data['predictions'])
            hop_metrics[hop] = {
                'f1': metrics['macro_f1'],
                'accuracy': metrics['accuracy'],
                'count': count,
                'total_tokens': data['total_tokens'],
                'avg_tokens': data['total_tokens'] / max(1, data['sample_count']),
                'prompt_tokens': data['prompt_tokens'],
                'completion_tokens': data['completion_tokens'],
                'agent_tokens': dict(data['agent_tokens'])
            }

    return hop_metrics


def print_token_stats_by_complexity(results: List[Dict]):
    """
    Count token consumption by complexity (brief/medium/complex)

    Args:
        results: List of results
    """
    by_complexity = defaultdict(lambda: {'count': 0, 'total_tokens': 0})

    for result in results:
        complexity = result.get('complexity', 'unknown')
        # Token counting requires retrieval from LLM client, simplified here
        by_complexity[complexity]['count'] += 1

    print("\nToken Usage by Complexity:")
    for complexity, stats in sorted(by_complexity.items()):
        print(f"  {complexity}: {stats['count']} samples")


def evaluate(results: List[Dict], dataset: str, mode: str) -> Dict:
    """
    Comprehensive evaluation function

    Args:
        results: List of results
        dataset: Dataset name
        mode: Mode (open/gold)

    Returns:
        Dictionary of evaluation metrics
    """
    # Extract predictions and labels
    predictions = [r.get('predicted_label', 'supports') for r in results]
    labels = [r.get('gold_label', '') for r in results]

    # Filter out samples without labels
    valid_pairs = [(p, l) for p, l in zip(predictions, labels) if l]
    if not valid_pairs:
        logger.error("No valid samples with labels found")
        return {}

    predictions, labels = zip(*valid_pairs)

    # Compute basic metrics
    eval_results = compute_macro_f1(list(predictions), list(labels))

    # HOVER dataset: compute HoverScore and analyze by hops
    if dataset.upper() == "HOVER":
        if mode == "open":
            hover_score = compute_hover_score(results)
            eval_results['hover_score'] = hover_score

        hop_metrics = evaluate_by_hops(results)
        eval_results['by_hops'] = hop_metrics

    return eval_results
