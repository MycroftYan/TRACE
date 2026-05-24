"""
Detailed intermediate process viewer

Read JSONL result files and format-output the complete processing flow for each sample.
Improvements:
  - Full output of all evidence (no truncation)
  - Full output of logic graph (no truncation)
  - Display hop count
  - Complex path correctly displays evidence for each sub-claim
"""
import json
import sys
import io
from typing import Dict, List

if hasattr(sys.stdout, 'buffer') and sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


def format_evidence_full(evidence_list: List[Dict], indent=4) -> str:
    """Format evidence list -- full output of all evidence without truncation"""
    if not evidence_list:
        return " " * indent + "(No evidence retrieved)"

    lines = []
    for i, ev in enumerate(evidence_list):
        text  = ev.get('text', '').replace('\n', ' ')
        score = ev.get('score', 0)
        docid = ev.get('docid', ev.get('doc_id', ''))
        lines.append(f"{' '*indent}[E{i+1}] (BM25={score:.4f}) docid={docid}")
        lines.append(f"{' '*indent}      {text}")
    return '\n'.join(lines)


def format_logic_graph_full(logic_graph: str, indent=4) -> str:
    """Format logic graph -- full output without truncation"""
    if not logic_graph:
        return " " * indent + "(No logic graph)"
    return '\n'.join(f"{' '*indent}{line}" for line in logic_graph.strip().split('\n'))


def format_subclaim_detail(sc: Dict, index: int) -> str:
    """Format detailed information for single sub-claim -- full version"""
    sc_id      = sc.get('subclaim_id', '?')
    original   = sc.get('original_text', '')
    rewritten  = sc.get('rewritten_text', '')
    verdict    = sc.get('verdict', '?')
    reasoning  = sc.get('reasoning', '')
    evidence   = sc.get('evidence', [])
    knowledge  = sc.get('extracted_knowledge', [])
    logic_graph = sc.get('logic_graph', '')

    verdict_mark = 'SUPPORTED' if verdict == 'SUPPORTED' else 'NOT_SUPPORTED'

    lines = [
        f"  +-- Subclaim {sc_id} " + "-" * 60,
        f"  | Original:  {original}",
    ]

    if original != rewritten:
        lines.append(f"  | Rewritten: {rewritten}")

    lines.append(f"  |")

    # Queries
    queries = sc.get('retrieval_queries', [])
    if queries:
        lines.append(f"  | Queries generated: {len(queries)}")
        for q in queries:
            lines.append(f'  |   - "{q}"')
        lines.append(f"  |")

    # Full evidence
    lines.append(f"  | Evidence retrieved: {len(evidence)} pieces")
    if evidence:
        lines.append(format_evidence_full(evidence, indent=6))
    else:
        lines.append("      (No evidence retrieved)")
    lines.append(f"  |")

    # Full logic graph
    lines.append(f"  | Logic Graph:")
    lines.append(format_logic_graph_full(logic_graph, indent=6))
    lines.append(f"  |")

    # Verdict + Reasoning (full)
    lines.append(f"  | Verdict: {verdict_mark}")
    if reasoning:
        lines.append(f"  | Reasoning: {reasoning}")

    # Symbol resolutions (explicit placeholders candidates)
    symbol_resolutions = sc.get('symbol_resolutions', [])
    if symbol_resolutions:
        lines.append(f"  | Symbol resolutions (explicit): {len(symbol_resolutions)}")
        for sr in symbol_resolutions:
            sym = sr.get('symbol', '?')
            cands = sr.get('candidates', [])
            lines.append(f"  |   ({sym}, {cands})")

    # Symbol map snapshot (after this round)
    symbol_map_snapshot = sc.get('symbol_map_snapshot', {})
    if symbol_map_snapshot:
        lines.append(f"  | Symbol map snapshot:")
        for sym, info in symbol_map_snapshot.items():
            desc = info.get('desc', '')
            values = info.get('values', [])
            src = info.get('source', '')
            label = f"[{desc} {sym}]" if desc else f"[{sym}]"
            lines.append(f"  |   {label} -> {values} (from {src})")

    # Knowledge (full)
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


def view_claim_detail(result: Dict):
    """View detailed processing flow for single claim"""
    uid      = result.get('uid', 'unknown')
    claim    = result.get('claim', '')
    gold     = result.get('gold_label', '?')
    pred     = result.get('predicted_label', '?')
    complexity = result.get('complexity')
    run_mode   = result.get('mode', '?')
    mode       = complexity if complexity else run_mode
    num_hops   = result.get('num_hops', '?')

    correct = 'OK' if pred == gold else 'WRONG'

    print('=' * 80)
    print(f"Claim ID: {uid}")
    print(f"Claim: {claim}")
    print(f"Gold: {gold} | Predicted: {pred} {correct}")
    print(f"Complexity: {mode} | RunMode: {run_mode} | Hops: {num_hops}")
    print('=' * 80)
    print()

    # Brief path
    if mode == 'brief':
        print("Path: Brief (No retrieval)")
        reasoning = result.get('reasoning', '')
        if reasoning:
            print(f"Reasoning: {reasoning}")
        print()
        return

    # Medium path
    if mode == 'medium':
        print("Path: Medium (Direct retrieval + single reasoning)")
        print()

        # Full evidence
        evidence = result.get('evidence', [])
        print(f"Evidence retrieved: {len(evidence)} pieces")
        print(format_evidence_full(evidence, indent=2))
        print()

        # Full logic graph
        logic_graph = result.get('logic_graph', '')
        if logic_graph:
            print("Logic Graph:")
            print(format_logic_graph_full(logic_graph, indent=2))
            print()

        # Verdict
        verdict   = result.get('verdict', '?')
        reasoning = result.get('reasoning', '')
        print(f"Verdict: {verdict}")
        if reasoning:
            print(f"Reasoning: {reasoning}")
        print()
        return

    # Complex / Gold path (display multi-hop details if any subclaim_results)
    if mode == 'complex' or run_mode == 'gold' or result.get('subclaim_results'):
        print("Path: Complex (Multi-hop reasoning)")
        print()

        # Structurer output
        subclaims    = result.get('subclaims', [])
        dependencies = result.get('dependencies', [])
        topo_order   = result.get('topological_order', [])

        print(f"Structurer Output:")
        print(f"  Total subclaims: {len(subclaims)}")
        print()

        print(f"  Subclaim definitions:")
        for sc in subclaims:
            sc_id   = sc.get('id', '?')
            text    = sc.get('text', '')
            symbols = sc.get('symbols', [])
            symbol_str = f"  -> [{', '.join(symbols)}]" if symbols else ""
            print(f"    {sc_id}: {text}{symbol_str}")
        print()

        if dependencies:
            print(f"  Dependencies (DAG):")
            for dep in dependencies:
                print(f"    {dep}")
            print()

        print(f"  Topological order: {' -> '.join(topo_order)}")
        print()

        # Detailed processing for each sub-claim
        sc_results = result.get('subclaim_results', [])
        print(f"Subclaim Processing ({len(sc_results)} subclaims):")
        print()
        for i, sc_res in enumerate(sc_results):
            print(format_subclaim_detail(sc_res, i))
            print()

        # Aggregated evidence statistics
        all_ev = result.get('all_evidence', [])
        total_ev_in_subs = sum(len(sr.get('evidence', [])) for sr in sc_results)
        print(f"Aggregated evidence: {total_ev_in_subs} pieces across all subclaims"
              f" (all_evidence key: {len(all_ev)} pieces)")
        print()

        # Gold evidence (if present)
        gold_ev = result.get('gold_evidence', [])
        if gold_ev:
            print(f"Gold evidence used: {len(gold_ev)} pieces")
            print(format_evidence_full(gold_ev, indent=2))
            print()

        # Final verdict
        print(f"Final Verdict: {pred}")
        print()
        return

    # Other cases
    print(f"Unknown mode: {mode}")
    print()


def main():
    import argparse
    parser = argparse.ArgumentParser(description='View detailed processing of claims')
    parser.add_argument('result_file', help='Path to JSONL result file')
    parser.add_argument('--index', type=int, help='View specific claim by index (0-based)')
    parser.add_argument('--uid', help='View specific claim by UID')
    parser.add_argument('--wrong-only', action='store_true', help='Only show wrong predictions')
    parser.add_argument('--complex-only', action='store_true', help='Only show complex claims')
    parser.add_argument('--output', '-o', help='Save output to file instead of stdout')
    args = parser.parse_args()

    # Read results
    results = []
    with open(args.result_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))

    print(f"Loaded {len(results)} results from {args.result_file}", file=sys.stderr)

    # Filter
    filtered = results
    if args.wrong_only:
        filtered = [r for r in filtered if r.get('predicted_label') != r.get('gold_label')]
        print(f"Filtered to {len(filtered)} wrong predictions", file=sys.stderr)
    if args.complex_only:
        filtered = [r for r in filtered if r.get('complexity') == 'complex']
        print(f"Filtered to {len(filtered)} complex claims", file=sys.stderr)

    # Redirect output
    original_stdout = sys.stdout
    if args.output:
        sys.stdout = open(args.output, 'w', encoding='utf-8')
        print(f"Writing to {args.output}...", file=sys.stderr)

    # View specific sample
    if args.index is not None:
        if 0 <= args.index < len(filtered):
            view_claim_detail(filtered[args.index])
        else:
            print(f"Error: Index {args.index} out of range [0, {len(filtered)-1}]",
                  file=sys.stderr)
        if args.output:
            sys.stdout.close()
            sys.stdout = original_stdout
        return

    if args.uid:
        found = next((r for r in filtered if r.get('uid') == args.uid), None)
        if found:
            view_claim_detail(found)
        else:
            print(f"Error: UID {args.uid} not found", file=sys.stderr)
        if args.output:
            sys.stdout.close()
            sys.stdout = original_stdout
        return

    # View all
    for i, r in enumerate(filtered):
        view_claim_detail(r)
        if i < len(filtered) - 1:
            print()
            print('-' * 80)
            print()

    if args.output:
        sys.stdout.close()
        sys.stdout = original_stdout


if __name__ == '__main__':
    main()
