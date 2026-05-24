"""
Experiment logging system: records results, hyperparameters, and token usage of each experiment.

Features:
  1. Each experiment is saved to ./experiments/YYYYMMDD_HHMMSS_{dataset}.json
  2. Simultaneously appended as one line to ./experiments/summary.jsonl (summary table)
  3. Automatically generates formatted detailed analysis report to ./experiments/YYYYMMDD_HHMMSS_{dataset}_report.txt
"""
import json
import os
import time
import threading
from datetime import datetime
from typing import Dict, List, Any

import config


EXPERIMENTS_DIR = "./experiments"
_summary_lock = threading.Lock()


def _timestamp_prefix(dataset: str) -> str:
    """Generate YYYYMMDD_HHMMSS_DATASET prefix"""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{ts}_{dataset}"


def save_experiment(
    results: List[Dict],
    eval_metrics: Dict,
    token_stats: Dict,
    dataset: str,
    mode: str,
    split: str,
    extra_info: Dict = None
) -> str:
    """
    Save a complete record of a single experiment.

    Args:
        results: Per-item results output from pipeline
        eval_metrics: Metrics returned by evaluate() (accuracy, macro_f1, by_hops, etc.)
        token_stats: Output from LLMClient.get_token_stats()
        dataset: Dataset name
        mode: open / gold
        split: train / dev
        extra_info: Optional additional notes

    Returns:
        Path to saved experiment JSON file
    """
    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
    prefix = _timestamp_prefix(dataset)

    # ---------- Summary metrics ----------
    total_tokens = sum(s.get('total_tokens', 0) for s in token_stats.values())
    total_calls  = sum(s.get('call_count', 0) for s in token_stats.values())

    hop_metrics = eval_metrics.get('by_hops', {})
    per_hop = {}
    for hop in sorted(hop_metrics.keys()):
        m = hop_metrics[hop]
        per_hop[str(hop)] = {
            'accuracy': round(m.get('accuracy', 0), 4),
            'f1':       round(m.get('f1', 0), 4),
            'count':    m.get('count', 0),
        }

    # ---------- Hyperparameter snapshot ----------
    hyperparams = {
        'LLM_MODEL':              config.LLM_MODEL,
        'MEDIUM_EVIDENCE_NUM':    config.MEDIUM_EVIDENCE_NUM,
        'COMPLEX_EVIDENCE_NUM':   config.COMPLEX_EVIDENCE_NUM,
        'BM25_K1':                config.BM25_K1,
        'BM25_B':                 config.BM25_B,
        'MAX_QUERIES_PER_SUBCLAIM': config.MAX_QUERIES_PER_SUBCLAIM,
        'DAG_MODE':               config.DAG_MODE,
        'USE_LOGIC_GRAPH':        config.USE_LOGIC_GRAPH,
        'DEFAULT_TEMPERATURE':    config.DEFAULT_TEMPERATURE,
    }

    # ---------- Detailed experiment record ----------
    experiment = {
        'timestamp':    datetime.now().isoformat(),
        'dataset':      dataset,
        'mode':         mode,
        'split':        split,
        'num_samples':  len(results),
        'hyperparams':  hyperparams,
        'metrics': {
            'accuracy':  round(eval_metrics.get('accuracy', 0), 4),
            'macro_f1':  round(eval_metrics.get('macro_f1', 0), 4),
            'precision': round(eval_metrics.get('precision', 0), 4),
            'recall':    round(eval_metrics.get('recall', 0), 4),
            'hover_score': eval_metrics.get('hover_score'),
            'per_hop':   per_hop,
        },
        'token_usage': {
            'total_tokens': total_tokens,
            'total_calls':  total_calls,
            'by_agent':     {k: dict(v) for k, v in token_stats.items()},
        },
        'extra': extra_info or {},
    }

    # Write complete JSON
    exp_path = os.path.join(EXPERIMENTS_DIR, f"{prefix}.json")
    with open(exp_path, 'w', encoding='utf-8') as f:
        json.dump(experiment, f, ensure_ascii=False, indent=2)

    # ---------- Append to summary.jsonl ----------
    summary_line = {
        'timestamp':    experiment['timestamp'],
        'dataset':      dataset,
        'mode':         mode,
        'split':        split,
        'num_samples':  len(results),
        'accuracy':     experiment['metrics']['accuracy'],
        'macro_f1':     experiment['metrics']['macro_f1'],
        'hover_score':  experiment['metrics'].get('hover_score'),
        'per_hop':      per_hop,
        'total_tokens': total_tokens,
        'total_calls':  total_calls,
        'model':        config.LLM_MODEL,
        'file':         os.path.basename(exp_path),
    }
    summary_path = os.path.join(EXPERIMENTS_DIR, "summary.jsonl")
    with _summary_lock:
        with open(summary_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(summary_line, ensure_ascii=False) + '\n')

    return exp_path


# ============================================================
# Detailed analysis report (automatically formatted output)
# ============================================================

def _fmt_evidence(evidence_list: List[Dict], max_items: int = 0) -> str:
    """Format evidence list (max_items=0 means output all)"""
    if not evidence_list:
        return "    (No evidence retrieved)"
    lines = []
    items = evidence_list if max_items == 0 else evidence_list[:max_items]
    for i, ev in enumerate(items):
        text  = ev.get('text', '').replace('\n', ' ')
        score = ev.get('score', 0)
        docid = ev.get('docid', ev.get('doc_id', ''))
        lines.append(f"    [E{i+1}] (BM25={score:.4f}) docid={docid}")
        lines.append(f"         {text}")
    if max_items and len(evidence_list) > max_items:
        lines.append(f"    ... and {len(evidence_list) - max_items} more")
    return '\n'.join(lines)


def _fmt_logic_graph(graph: str) -> str:
    """Format logic graph (complete output, no truncation)"""
    if not graph:
        return "    (No logic graph)"
    return '\n'.join(f"    {line}" for line in graph.strip().split('\n'))


def _fmt_subclaim(sc: Dict) -> str:
    """Format complete processing flow of a single subclaim"""
    sc_id      = sc.get('subclaim_id', '?')
    original   = sc.get('original_text', '')
    rewritten  = sc.get('rewritten_text', '')
    verdict    = sc.get('verdict', '?')
    reasoning  = sc.get('reasoning', '')
    evidence   = sc.get('evidence', [])
    graph      = sc.get('logic_graph', '')
    knowledge  = sc.get('extracted_knowledge', [])

    verdict_mark = 'SUPPORTED' if verdict == 'SUPPORTED' else 'NOT_SUPPORTED'

    lines = [
        f"  +-- Subclaim {sc_id} " + "-" * 60,
        f"  | Original:  {original}",
    ]
    if original != rewritten:
        lines.append(f"  | Rewritten: {rewritten}")
    lines.append(f"  |")

    # Complete evidence
    lines.append(f"  | Evidence: {len(evidence)} pieces")
    if evidence:
        lines.append(_fmt_evidence(evidence))
    else:
        lines.append("    (No evidence retrieved)")
    lines.append(f"  |")

    # Complete logic graph
    lines.append(f"  | Logic Graph:")
    lines.append(_fmt_logic_graph(graph))
    lines.append(f"  |")

    # Verdict
    lines.append(f"  | Verdict: {verdict_mark}")
    lines.append(f"  | Reasoning: {reasoning}")

    # Knowledge triples
    if knowledge:
        lines.append(f"  | Knowledge extracted: {len(knowledge)} triples")
        for k in knowledge:
            subj = k.get('subject', '?')
            rel  = k.get('relation', '?')
            obj  = k.get('object', '?')
            conf = k.get('confidence', '?')
            lines.append(f"  |   ({subj}, {rel}, {obj}) [{conf}]")
    lines.append(f"  +" + "-" * 70)
    return '\n'.join(lines)


def generate_report(
    results: List[Dict],
    eval_metrics: Dict,
    token_stats: Dict,
    dataset: str,
    mode: str,
    split: str,
    report_path: str = None,
) -> str:
    """
    Generate formatted detailed analysis report, write to file, and return path.

    Report content:
      - Overall statistics (accuracy, F1, per-hop, token)
      - Complete intermediate results for each claim (complete evidence, complete logic graph, hop count)
    """
    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
    if report_path is None:
        prefix = _timestamp_prefix(dataset)
        report_path = os.path.join(EXPERIMENTS_DIR, f"{prefix}_report.txt")

    total_tokens = sum(s.get('total_tokens', 0) for s in token_stats.values())
    total_calls  = sum(s.get('call_count', 0) for s in token_stats.values())
    hop_metrics  = eval_metrics.get('by_hops', {})

    with open(report_path, 'w', encoding='utf-8') as f:
        # ===== Overview =====
        f.write("=" * 80 + "\n")
        f.write(f"  Experiment Report  |  {dataset} / {mode} / {split}\n")
        f.write(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")

        n = len(results)
        correct = sum(1 for r in results
                      if r.get('predicted_label') == r.get('gold_label'))
        f.write(f"Samples: {n}  |  Correct: {correct}  |  Accuracy: {correct/n*100:.1f}%\n")
        f.write(f"Macro-F1: {eval_metrics.get('macro_f1', 0):.4f}  |  "
                f"Precision: {eval_metrics.get('precision', 0):.4f}  |  "
                f"Recall: {eval_metrics.get('recall', 0):.4f}\n")
        hs = eval_metrics.get('hover_score')
        if hs is not None:
            f.write(f"HoverScore: {hs:.4f}\n")
        f.write("\n")

        # Per-hop
        f.write("Per-hop breakdown:\n")
        f.write(f"  {'Hop':<6s} {'Count':>6s} {'Accuracy':>10s} {'F1':>10s} {'AvgTokens':>12s}\n")
        f.write(f"  {'-'*6} {'-'*6} {'-'*10} {'-'*10} {'-'*12}\n")
        for hop in sorted(hop_metrics.keys()):
            m = hop_metrics[hop]
            f.write(f"  {hop:<6}  {m.get('count',0):>5}  {m.get('accuracy',0)*100:>9.1f}%  {m.get('f1',0):>9.4f}  {m.get('avg_tokens',0):>12.1f}\n")
            if 'agent_tokens' in m:
                agent_shares = [f"{agent}={tokens:,}" for agent, tokens in m['agent_tokens'].items()]
                f.write(f"    - Agents: {', '.join(agent_shares)}\n")
        f.write("\n")

        # Token usage
        f.write(f"Token Usage: {total_tokens:,} tokens / {total_calls} calls\n")
        for name, stats in sorted(token_stats.items()):
            f.write(f"  {name:20s}: {stats.get('total_tokens',0):>10,} "
                    f"({stats.get('call_count',0):>4} calls)\n")
        f.write("\n")

        # ===== Detailed claim-by-claim =====
        f.write("=" * 80 + "\n")
        f.write("  DETAILED CLAIM-BY-CLAIM ANALYSIS\n")
        f.write("=" * 80 + "\n\n")

        for idx, r in enumerate(results):
            uid   = r.get('uid', 'unknown')
            claim = r.get('claim', '')
            gold  = r.get('gold_label', '?')
            pred  = r.get('predicted_label', '?')
            comp  = r.get('complexity', r.get('mode', '?'))
            hops  = r.get('num_hops', '?')
            ok    = 'OK' if pred == gold else 'WRONG'

            f.write("-" * 80 + "\n")
            f.write(f"[{idx+1}/{n}] {ok}  |  uid: {uid}\n")
            f.write(f"Claim: {claim}\n")
            f.write(f"Gold: {gold}  |  Predicted: {pred}  |  "
                    f"Complexity: {comp}  |  Hops: {hops}\n\n")

            if comp == 'brief':
                f.write(f"Path: Brief (No retrieval)\n")
                f.write(f"Reasoning: {r.get('reasoning', '')}\n\n")
                continue

            if comp == 'medium':
                f.write(f"Path: Medium\n")
                evidence = r.get('evidence', [])
                f.write(f"Evidence: {len(evidence)} pieces\n")
                f.write(_fmt_evidence(evidence) + "\n\n")
                graph = r.get('logic_graph', '')
                f.write(f"Logic Graph:\n")
                f.write(_fmt_logic_graph(graph) + "\n\n")
                f.write(f"Verdict: {r.get('verdict', '?')}\n")
                f.write(f"Reasoning: {r.get('reasoning', '')}\n\n")
                continue

            if comp == 'complex':
                f.write(f"Path: Complex (Multi-hop)\n\n")

                # Structurer
                subclaims = r.get('subclaims', [])
                deps      = r.get('dependencies', [])
                topo      = r.get('topological_order', [])
                f.write(f"Structurer: {len(subclaims)} subclaims\n")
                for sc in subclaims:
                    sid  = sc.get('id', '?')
                    text = sc.get('text', '')
                    syms = sc.get('symbols', [])
                    sym_str = f"  -> [{', '.join(syms)}]" if syms else ""
                    f.write(f"  {sid}: {text}{sym_str}\n")
                if deps:
                    f.write(f"Dependencies: {deps}\n")
                f.write(f"Topological order: {' -> '.join(topo)}\n\n")

                # Each subclaim
                sc_results = r.get('subclaim_results', [])
                for sc_res in sc_results:
                    f.write(_fmt_subclaim(sc_res) + "\n\n")

                # Aggregated evidence
                all_ev = r.get('all_evidence', [])
                f.write(f"Aggregated evidence: {len(all_ev)} pieces total\n")

                f.write(f"\nFinal Verdict: {pred}\n\n")
                continue

            # Unknown
            f.write(f"(Unknown complexity: {comp})\n\n")

    return report_path
