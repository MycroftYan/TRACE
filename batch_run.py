"""
Batch execution script: supports full dataset testing and optional stratified sampling
Default runs complete dataset; use -n to specify sample count for stratified sampling

Usage:
  python batch_run.py              # Default full dataset test
  python batch_run.py -n 100       # Specify sample count (stratified sampling)
  python batch_run.py --split dev  # Full dev set test
  python batch_run.py --hops 2     # Run only 2-hop claims (HOVER, full dataset)
  python batch_run.py --hops 2 3 -n 300  # Run only 2/3-hop stratified sampling
"""
import sys
import os
import io
import json
import time
import random
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

# UTF-8 output
if hasattr(sys.stdout, 'buffer') and sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'buffer') and sys.stderr.encoding != 'utf-8':
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

sys.path.insert(0, 'src')
# JAVA_HOME is automatically set by retriever_utils (priority: JDK 21 in conda environment)

import logging
import sys

# Custom Handler to resolve OSError caused by multi-threaded stdout.flush() on Windows
class SafeStreamHandler(logging.StreamHandler):
    def emit(self, record):
        try:
            super().emit(record)
        except OSError as e:
            if e.errno == 22:
                pass  # Ignore Windows invalid argument error
            else:
                raise

    def flush(self):
        try:
            if self.stream and hasattr(self.stream, 'flush'):
                self.stream.flush()
        except OSError as e:
            if e.errno == 22:
                pass
            else:
                raise

_fh = logging.FileHandler('fact_checking.log', encoding='utf-8')
_fh.setLevel(logging.INFO)
_fh.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
_ch = SafeStreamHandler(sys.stdout)
_ch.setLevel(logging.WARNING)  # Console only shows warnings and above
_ch.setFormatter(logging.Formatter('%(levelname)s - %(message)s'))
logging.basicConfig(level=logging.INFO, handlers=[_fh, _ch])
logging.getLogger('httpx').setLevel(logging.WARNING)
logging.getLogger('httpcore').setLevel(logging.WARNING)

from data_utils import load_data, save_results, load_results
from pipeline import Pipeline
from evaluation import evaluate
from llm_client import get_llm_client
from experiment_logger import save_experiment, generate_report
import config

# ========== Default Configuration ==========
DEFAULT_SAMPLES = 200
DATASET = 'HOVER'
SPLIT = 'dev'
MODE = 'open'
RANDOM_SEED = 42
# ==============================


def parse_args():
    parser = argparse.ArgumentParser(description='Batch run fact-checking pipeline')
    parser.add_argument('-n', type=int, default=None,
                        help='Number of samples for stratified sampling; if omitted, run full dataset')
    parser.add_argument('--dataset', default=DATASET, choices=['HOVER', 'FEVEROUS', 'SCIFACT'], help='Dataset name')
    parser.add_argument('--split', default=SPLIT, choices=['train', 'dev', 'test'], help='Data split')
    parser.add_argument('--mode', default=MODE, choices=['open', 'gold'], help='Pipeline mode')
    parser.add_argument('--seed', type=int, default=RANDOM_SEED, help='Random seed')
    parser.add_argument('--resume_path', type=str, default=None, help='Path to existing .jsonl file to resume from')
    parser.add_argument('--hops', type=int, nargs='+', default=None,
                        help='Filter by num_hops (HOVER only), e.g., --hops 2 or --hops 2 3')
    return parser.parse_args()


def stratified_sample(all_data, total_n, seed=42):
    """
    Stratified sampling by current existing (label, num_hops) groups, attempting to meet total_n.
    If some groups have insufficient samples, remaining quota is reallocated to other groups with capacity.
    """
    rng = random.Random(seed)

    # Group by (label, num_hops)
    groups = {}
    for i, d in enumerate(all_data):
        key = (d.get('label', ''), d.get('num_hops', 0))
        groups.setdefault(key, []).append((i, d))

    if total_n <= 0 or not groups:
        return [], []

    # Maximum available samples
    max_available = len(all_data)
    target_n = min(total_n, max_available)

    # Use only existing and non-empty groups
    keys = [k for k, v in groups.items() if v]
    group_count = len(keys)

    # First round: uniform allocation
    base = target_n // group_count
    remainder = target_n % group_count
    rng.shuffle(keys)

    target_per_group = {k: min(base, len(groups[k])) for k in keys}
    for k in keys[:remainder]:
        if target_per_group[k] < len(groups[k]):
            target_per_group[k] += 1

    # Second round: redistribute deficit from capacity-constrained groups to those with surplus capacity
    current_total = sum(target_per_group.values())
    deficit = target_n - current_total
    while deficit > 0:
        expandable = [k for k in keys if target_per_group[k] < len(groups[k])]
        if not expandable:
            break
        rng.shuffle(expandable)
        for k in expandable:
            if deficit <= 0:
                break
            target_per_group[k] += 1
            deficit -= 1

    sampled = []
    indices = []
    for key, n in target_per_group.items():
        pool = groups[key]
        selected = rng.sample(pool, n) if len(pool) > n else pool
        for idx, d in selected:
            sampled.append(d)
            indices.append(idx)

    # Shuffle to avoid clustering by type
    combined = list(zip(indices, sampled))
    rng.shuffle(combined)
    indices, sampled = zip(*combined) if combined else ([], [])

    return list(sampled), list(indices)


def print_summary(all_results, data, total_target, dataset, mode, split):
    """Print complete evaluation summary including cross-tabulation"""
    from collections import Counter

    n = len(all_results)
    correct = sum(1 for r in all_results if r.get('predicted_label') == r.get('gold_label'))

    print(f"\n{'='*70}")
    print(f"  Progress: {n}/{total_target} | Accuracy: {correct}/{n} ({100*correct/n:.1f}%)")
    print(f"{'='*70}")

    # --- Evaluation Metrics ---
    eval_results = evaluate(all_results, dataset, mode)
    print(f"\n  Macro F1: {eval_results.get('macro_f1', 0):.4f}")
    if 'hover_score' in eval_results and eval_results['hover_score'] is not None:
        print(f"  HoverScore: {eval_results['hover_score']:.4f}")

    # --- Per-label Statistics ---
    print(f"\n  Per-label accuracy:")
    for label in ['supports', 'refutes']:
        subset = [r for r in all_results if r.get('gold_label') == label]
        if subset:
            c = sum(1 for r in subset if r.get('predicted_label') == label)
            print(f"    gold={label:10s}: {c}/{len(subset)} ({100*c/len(subset):.1f}%)")

    # --- Per-complexity Statistics ---
    print(f"\n  Per-complexity accuracy:")
    for comp in ['brief', 'medium', 'complex']:
        subset = [r for r in all_results if r.get('complexity') == comp]
        if subset:
            c = sum(1 for r in subset if r.get('predicted_label') == r.get('gold_label'))
            print(f"    {comp:10s}: {c}/{len(subset)} ({100*c/len(subset):.1f}%)")

    # --- Per-hop breakdown ---
    # Retrieve hop information from results or original data
    uid_to_hop = {}
    for d in data:
        uid_to_hop[d.get('uid', d.get('id', ''))] = d.get('num_hops', 0)
    for r in all_results:
        if r.get('num_hops'):
            uid_to_hop[r.get('uid', '')] = r['num_hops']

    hops_present = sorted(set(uid_to_hop.values()) - {0, 'unknown'})
    if hops_present:
        print(f"\n  Per-hop breakdown:")
        print(f"    {'Hop':>6s} {'Count':>6s} {'Accuracy':>10s} {'F1':>10s} {'AvgTokens':>12s}")
        print(f"    {'------':>6s} {'------':>6s} {'----------':>10s} {'----------':>10s} {'------------':>12s}")

        # Retrieve detailed metrics already computed by evaluation.py (including tokens)
        hop_metrics = eval_results.get('by_hops', {})

        for hop in hops_present:
            if hop in hop_metrics:
                m = hop_metrics[hop]
                print(f"    {hop:>6d} {m['count']:>6d} {m['accuracy']*100:>9.1f}% {m['f1']:>10.4f} {m['avg_tokens']:>12,.1f}")
                # Print agent breakdown
                agent_shares = [f"{agent}={tokens:,}" for agent, tokens in m['agent_tokens'].items()]
                print(f"      - Agents: {', '.join(agent_shares)}")
            else:
                # Fallback logic: if eval_results didn't compute it, calculate basic metrics manually
                hop_results = [r for r in all_results if uid_to_hop.get(r.get('uid', '')) == hop]
                if hop_results:
                    c = sum(1 for r in hop_results if r.get('predicted_label') == r.get('gold_label'))
                    acc = 100 * c / len(hop_results)
                    print(f"    {hop:>6d} {len(hop_results):>6d} {acc:>9.1f}% {'-':>10s} {'-':>12s}")

    # --- Label x Hop cross-tabulation (percentage) ---
    if hops_present:
        hop_header = ''.join(f' {h}-hop   ' for h in hops_present)
        print(f"\n  Label x Hop accuracy (%):")
        print(f"    {'':14s}{hop_header}")
        print(f"    {'':14s}{'--------' * len(hops_present)}")
        for label in ['supports', 'refutes']:
            row = f"    {label:14s}"
            for hop in hops_present:
                hop_subset = [r for r in all_results
                              if r.get('gold_label') == label
                              and uid_to_hop.get(r.get('uid', '')) == hop]
                if hop_subset:
                    c = sum(1 for r in hop_subset if r.get('predicted_label') == r.get('gold_label'))
                    pct = 100 * c / len(hop_subset)
                    row += f" {pct:5.1f}%  "
                else:
                    row += f"    -    "
            print(row)

    # --- Label x Complexity cross-tabulation (percentage) ---
    comps = ['brief', 'medium', 'complex']
    comp_header = ''.join(f' {c:>8s} ' for c in comps)
    print(f"\n  Label x Complexity accuracy (%):")
    print(f"    {'':14s}{comp_header}")
    print(f"    {'':14s}{'----------' * len(comps)}")
    for label in ['supports', 'refutes']:
        row = f"    {label:14s}"
        for comp in comps:
            comp_subset = [r for r in all_results
                           if r.get('gold_label') == label
                           and r.get('complexity') == comp]
            if comp_subset:
                c = sum(1 for r in comp_subset if r.get('predicted_label') == r.get('gold_label'))
                pct = 100 * c / len(comp_subset)
                row += f"  {pct:5.1f}%  "
            else:
                row += f"      -    "
        print(row)

    # --- Token Statistics ---
    llm_client = get_llm_client()
    token_stats = llm_client.get_token_stats()
    total_tokens = 0
    print(f"\n  Token Usage:")
    for name, stats in sorted(token_stats.items()):
        print(f"    {name:20s}: {stats['total_tokens']:>10,} ({stats['call_count']:>4} calls)")
        total_tokens += stats['total_tokens']
    print(f"    {'TOTAL':20s}: {total_tokens:>10,}")

    return eval_results, token_stats


def main():
    args = parse_args()

    dataset = args.dataset
    split = args.split
    mode = args.mode
    seed = args.seed
    sample_n = args.n
    hops_filter = args.hops

    config.DATASET = dataset
    config.MODE = mode
    config.SPLIT = split

    import datetime
    # Load all data
    all_data = load_data(dataset, split)

    # Optional: filter by hops (HOVER only)
    if hops_filter is not None:
        if dataset.upper() != 'HOVER':
            raise ValueError("--hops is only supported for HOVER dataset")
        hops_set = set(hops_filter)
        all_data = [d for d in all_data if d.get('num_hops') in hops_set]
        print(f"Applied hops filter: {sorted(hops_set)} -> remaining {len(all_data)} samples")
        if not all_data:
            raise ValueError(f"No samples left after --hops filter: {sorted(hops_set)}")

    full_mode = sample_n is None

    if full_mode:
        # Default full dataset test: use all data
        data = all_data
        total_target = len(data)
        tag = f"{dataset}_{mode}_{split}_full"
        # Use specified resume_path if provided; otherwise use new filename with timestamp
        if args.resume_path:
            output_path = args.resume_path
            print(f"Resuming from specified path: {output_path}")
        else:
            output_path = f'./output/{tag}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.jsonl'

        index_path = None  # Full dataset test does not need index file
        print(f"=== FULL DATASET MODE: {total_target} samples ===")
    else:
        # Sampling test (only enabled when -n is explicitly passed)
        total_target = sample_n
        tag = f"{dataset}_{mode}_{split}_{total_target}"

        if args.resume_path:
            output_path = args.resume_path
            print(f"Resuming from specified path: {output_path}")
        else:
            output_path = f'./output/{tag}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.jsonl'

        index_path = f'./output/pilot{total_target}_{split}_sample_indices.json'

        if os.path.exists(index_path):
            with open(index_path, 'r') as f:
                saved = json.load(f)
            indices = saved['indices']

            # Index file is saved based on a certain version of all_data; when --hops filter is applied, length changes
            # Here we perform bounds checking; if incompatible, regenerate and overwrite index file
            max_valid = len(all_data) - 1
            out_of_range = [i for i in indices if i < 0 or i > max_valid]

            need_regen = False
            regen_reason = None
            if out_of_range:
                need_regen = True
                regen_reason = f"indices out of range for current data (len={len(all_data)})"
            elif len(indices) != total_target:
                need_regen = True
                regen_reason = f"saved sample size={len(indices)} != requested -n {total_target}"

            if need_regen:
                print(
                    f"Existing indices in {index_path} are incompatible ({regen_reason}). "
                    f"Regenerating sample indices..."
                )
                data, indices = stratified_sample(all_data, total_target, seed)
                os.makedirs(os.path.dirname(index_path), exist_ok=True)
                with open(index_path, 'w') as f:
                    json.dump({'indices': indices, 'seed': seed}, f)
                print(f"Recreated stratified sample, saved indices to {index_path}")
            else:
                data = [all_data[i] for i in indices]
                print(f"Loaded existing sample indices from {index_path}")
        else:
            data, indices = stratified_sample(all_data, total_target, seed)
            os.makedirs(os.path.dirname(index_path), exist_ok=True)
            with open(index_path, 'w') as f:
                json.dump({'indices': indices, 'seed': seed}, f)
            print(f"Created stratified sample, saved indices to {index_path}")

        requested_n = total_target
        total_target = len(data)
        if total_target < requested_n:
            print(f"Warning: requested -n {requested_n}, but only sampled {total_target} items after stratification/filtering")

    # Print sampling distribution
    from collections import Counter
    label_dist = Counter(d.get('label') for d in data)
    hop_dist = Counter(d.get('num_hops') for d in data)
    cross_dist = Counter((d.get('label'), d.get('num_hops')) for d in data)
    print(f"Total: {len(data)} samples")
    print(f"  Labels: {dict(label_dist)}")
    print(f"  Hops: {dict(sorted(hop_dist.items()))}")
    print(f"  Cross: {dict(sorted(cross_dist.items()))}")
    print()

    # Load existing results (checkpoint resume)
    existing_results = []
    processed_uids = set()
    if os.path.exists(output_path):
        existing_results = load_results(output_path)
        processed_uids = {r['uid'] for r in existing_results}
        print(f"Resuming: {len(processed_uids)} already processed")

    remaining = [d for d in data if d.get('uid', d.get('id', 'unknown')) not in processed_uids]
    if not remaining:
        print("All samples already processed!")
    else:
        # Parallel processing logic
        results = existing_results.copy()
        results_lock = threading.Lock()
        t0 = time.time()
        processed_count = len(processed_uids)
        total_to_process = len(remaining)

        # Pre-load singleton Pipeline components once (e.g., spaCy model)
        print("Initializing base pipeline components...")
        _temp_pipeline = Pipeline(mode=mode, dataset=dataset)
        del _temp_pipeline

        def process_single_claim(claim_data):
            # Create independent Pipeline instance for each thread to ensure physical isolation of KnowledgeBase
            thread_pipeline = Pipeline(mode=mode, dataset=dataset)
            uid = claim_data.get('uid', claim_data.get('id', 'unknown'))
            claim = claim_data.get('claim', '')
            gold = claim_data.get('label', '')

            try:
                result = thread_pipeline.process_claim(claim_data)
                pred = result.get('predicted_label', '?')
                hops = result.get('num_hops', '?')

                with results_lock:
                    results.append(result)
                    # Save every 5 results
                    if len(results) % 5 == 0:
                        save_results(results, output_path)

                return f"{pred:8s} (gold={gold:8s}) {hops}-hop  {claim[:60]}..."
            except Exception as e:
                err_result = {
                    'uid': uid, 'claim': claim, 'error': str(e),
                    'gold_label': gold, 'predicted_label': 'supports'
                }
                with results_lock:
                    results.append(err_result)
                return f"ERROR: {e}"

        max_workers = getattr(config, 'MAX_WORKERS', 3)
        print(f"\nStarting parallel processing with {max_workers} workers...")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_claim = {executor.submit(process_single_claim, c): c for c in remaining}

            completed = 0
            for future in as_completed(future_to_claim):
                completed += 1
                status_msg = future.result()
                elapsed = time.time() - t0
                avg = elapsed / completed
                print(f"  [{processed_count + completed}/{total_target}] {status_msg}  avg={avg:.1f}s/sample")

        # Final save
        save_results(results, output_path)
        elapsed = time.time() - t0
        print(f"\nAll samples done: {total_to_process} samples in {elapsed:.0f}s ({elapsed/total_to_process:.1f}s/sample)")

    # Output evaluation summary
    if os.path.exists(output_path):
        all_results = load_results(output_path)
        eval_results, token_stats = print_summary(all_results, data, total_target, dataset, mode, split)

        # Save experiment log + detailed report
        try:
            exp_path = save_experiment(
                results=all_results,
                eval_metrics=eval_results,
                token_stats=token_stats,
                dataset=dataset,
                mode=mode,
                split=split,
                extra_info={'total_target': total_target,
                            'full_mode': full_mode},
            )
            print(f"\n  Experiment saved to: {exp_path}")

            report_path = generate_report(
                results=all_results,
                eval_metrics=eval_results,
                token_stats=token_stats,
                dataset=dataset,
                mode=mode,
                split=split,
            )
            print(f"  Detail report saved to: {report_path}")
        except Exception as e:
            print(f"  WARNING: Failed to save experiment log: {e}")

        if len(all_results) < total_target:
            print(f"\nRun this script again to process next batch.")
        print(f"{'='*70}")


if __name__ == '__main__':
    main()
