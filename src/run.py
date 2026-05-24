"""
Main entry script
"""
import argparse
import logging
import os
import sys
import io
from tqdm import tqdm

# Set output stream to use UTF-8 encoding (avoid Windows GBK encoding errors)
if hasattr(sys.stdout, 'buffer') and sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'buffer') and sys.stderr.encoding != 'utf-8':
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from pipeline import Pipeline
from data_utils import load_data, save_results, load_results
from evaluation import evaluate
from llm_client import get_llm_client
import config

# Configure logging: file records detailed INFO, console only outputs WARNING and above (avoid excessive output that kills process)
_file_handler = logging.FileHandler('fact_checking.log', encoding='utf-8')
_file_handler.setLevel(logging.INFO)
_file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))

_console_handler = logging.StreamHandler(sys.stdout)
_console_handler.setLevel(logging.WARNING)
_console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

logging.basicConfig(level=logging.INFO, handlers=[_file_handler, _console_handler])
logger = logging.getLogger(__name__)

# Suppress httpx HTTP request logging (very frequent, takes up most of terminal output)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


def parse_args():
    parser = argparse.ArgumentParser(description='Fact-Checking Multi-Agent System')

    # Dataset and mode
    parser.add_argument('--dataset', type=str, default='HOVER', choices=['HOVER', 'FEVEROUS', 'SCIFACT'],
                        help='Dataset to use')
    parser.add_argument('--mode', type=str, default='open', choices=['open', 'gold'],
                        help='Evaluation mode: open-book or gold evidence')
    parser.add_argument('--split', type=str, default='dev', choices=['train', 'dev', 'test'],
                        help='Data split to use')

    # Output path
    parser.add_argument('--output_path', type=str, default=None,
                        help='Path to save results (default: auto-generated)')

    # Ablation experiments
    parser.add_argument('--ablation', type=str, default='none',
                        choices=['none', 'no_decomp', 'no_dag', 'no_graph', 'no_both'],
                        help='Ablation experiment type: '
                             'none=full system, '
                             'no_decomp=DAG_MODE=none (no decomposition), '
                             'no_dag=DAG_MODE=flat (independent subclaims), '
                             'no_graph=no logic graph, '
                             'no_both=flat+no graph')

    # Pilot run
    parser.add_argument('--pilot_num', type=int, default=0,
                        help='Number of samples for pilot run (0 = all)')

    # Resume from checkpoint
    parser.add_argument('--resume', action='store_true',
                        help='Resume from existing output file')

    return parser.parse_args()


def setup_ablation(ablation_type: str):
    """
    Configure ablation experiment switches
    """
    if ablation_type == 'no_decomp':
        config.DAG_MODE = 'none'
        config.USE_LOGIC_GRAPH = True
        logger.info("Ablation: No decomposition (DAG_MODE=none)")
    elif ablation_type == 'no_dag':
        config.DAG_MODE = 'flat'
        config.USE_LOGIC_GRAPH = True
        logger.info("Ablation: Flat independent decomposition (DAG_MODE=flat)")
    elif ablation_type == 'no_graph':
        config.DAG_MODE = 'dag'
        config.USE_LOGIC_GRAPH = False
        logger.info("Ablation: No logic graph (USE_LOGIC_GRAPH=False)")
    elif ablation_type == 'no_both':
        config.DAG_MODE = 'flat'
        config.USE_LOGIC_GRAPH = False
        logger.info("Ablation: Flat decomposition + no logic graph")
    else:
        config.DAG_MODE = 'dag'
        config.USE_LOGIC_GRAPH = True
        logger.info("Running full system (no ablation)")


def main():
    args = parse_args()

    # Configure ablation experiment
    setup_ablation(args.ablation)

    # Update config
    config.DATASET = args.dataset
    config.MODE = args.mode
    config.SPLIT = args.split

    # Determine output path
    if args.output_path is None:
        output_dir = config.OUTPUT_DIR
        os.makedirs(output_dir, exist_ok=True)

        ablation_suffix = f"_{args.ablation}" if args.ablation != 'none' else ""
        pilot_suffix = f"_pilot{args.pilot_num}" if args.pilot_num > 0 else ""

        output_filename = f"{args.dataset}_{args.mode}_{args.split}{ablation_suffix}{pilot_suffix}.jsonl"
        args.output_path = os.path.join(output_dir, output_filename)

    logger.info(f"Output will be saved to: {args.output_path}")

    # Load data
    logger.info(f"Loading {args.dataset} {args.split} data...")
    data = load_data(args.dataset, args.split)

    if args.pilot_num > 0:
        data = data[:args.pilot_num]
        logger.info(f"Pilot run: processing {len(data)} samples")
    else:
        logger.info(f"Processing {len(data)} samples")

    # Resume from checkpoint: load existing results
    existing_results = []
    processed_uids = set()

    if args.resume and os.path.exists(args.output_path):
        existing_results = load_results(args.output_path)
        processed_uids = {r['uid'] for r in existing_results}
        logger.info(f"Resuming: {len(processed_uids)} samples already processed")

    # Initialize Pipeline
    pipeline = Pipeline(mode=args.mode, dataset=args.dataset)

    # Process data
    results = existing_results.copy()

    for claim_data in tqdm(data, desc="Processing claims"):
        uid = claim_data.get('uid', claim_data.get('id', 'unknown'))

        # Skip already processed
        if uid in processed_uids:
            continue

        try:
            result = pipeline.process_claim(claim_data)
            results.append(result)

            # Periodically save (every 10 results)
            if len(results) % 10 == 0:
                save_results(results, args.output_path)
                logger.info(f"Checkpoint: saved {len(results)} results")

        except Exception as e:
            logger.error(f"Failed to process claim {uid}: {e}")
            # Record failed sample
            results.append({
                'uid': uid,
                'claim': claim_data.get('claim', ''),
                'error': str(e),
                'predicted_label': 'supports'
            })

    # Final save
    save_results(results, args.output_path)
    logger.info(f"Processing complete. Total results: {len(results)}")

    # Evaluation
    eval_results = evaluate(results, args.dataset, args.mode)

    # Print evaluation results
    report_lines = []
    report_lines.append("\n" + "=" * 50)
    report_lines.append("EVALUATION RESULTS")
    report_lines.append("=" * 50)
    report_lines.append(f"Dataset: {args.dataset} | Mode: {args.mode} | Split: {args.split}")
    report_lines.append(f"Ablation: {args.ablation}")
    report_lines.append(f"Total samples: {len(results)}")
    report_lines.append("-" * 50)

    if 'macro_f1' in eval_results:
        report_lines.append(f"Macro F1: {eval_results['macro_f1']:.4f}")
        report_lines.append(f"Accuracy: {eval_results['accuracy']:.4f}")
        report_lines.append(f"Precision: {eval_results['precision']:.4f}")
        report_lines.append(f"Recall: {eval_results['recall']:.4f}")

    if 'hover_score' in eval_results and eval_results['hover_score'] is not None:
        report_lines.append(f"HoverScore: {eval_results['hover_score']:.4f}")

    if 'by_hops' in eval_results:
        report_lines.append("\nResults by hop count:")
        for hop, metrics in sorted(eval_results['by_hops'].items()):
            report_lines.append(f"  {hop}-hop: F1={metrics['f1']:.4f}, Acc={metrics['accuracy']:.4f}, N={metrics['count']}")
            if 'total_tokens' in metrics:
                report_lines.append(f"    - Tokens: Total={metrics['total_tokens']:,}, Avg={metrics['avg_tokens']:.1f}")
                agent_shares = [f"{agent}={tokens:,}" for agent, tokens in metrics['agent_tokens'].items()]
                report_lines.append(f"    - Agents: {', '.join(agent_shares)}")

    # Token statistics
    llm_client = get_llm_client()
    token_stats = llm_client.get_token_stats()

    report_lines.append("\nOverall Token Usage Statistics:")
    report_lines.append("-" * 50)
    total_tokens = 0
    for agent_name, stats in sorted(token_stats.items()):
        report_lines.append(f"{agent_name:20s}: {stats['total_tokens']:>10,} tokens ({stats['call_count']:>5} calls)")
        total_tokens += stats['total_tokens']
    report_lines.append("-" * 50)
    report_lines.append(f"{'TOTAL':20s}: {total_tokens:>10,} tokens")

    # Cost estimation
    estimated_cost = total_tokens * 0.0003
    report_lines.append(f"Estimated cost: ¥{estimated_cost:.2f}")

    if args.pilot_num > 0:
        full_data_size = len(load_data(args.dataset, args.split))
        estimated_total_tokens = total_tokens * (full_data_size / args.pilot_num)
        estimated_total_cost = estimated_total_tokens * 0.0003
        estimated_time_hours = (full_data_size / args.pilot_num) * (len(results) * 30 / 3600)

        report_lines.append(f"\nEstimated for full dataset ({full_data_size} samples):")
        report_lines.append(f"  Total tokens: {estimated_total_tokens:,.0f}")
        report_lines.append(f"  Total cost: ¥{estimated_total_cost:.2f}")
        report_lines.append(f"  Estimated time: {estimated_time_hours:.1f} hours")

    report_lines.append("=" * 50)

    # Output to terminal
    report_text = "\n".join(report_lines)
    print(report_text)

    # Save to report file
    report_path = args.output_path.replace(".jsonl", "_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    logger.info(f"Detailed report saved to: {report_path}")

    logger.info("All done!")


if __name__ == "__main__":
    main()
