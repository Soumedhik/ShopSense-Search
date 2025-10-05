"""Command-line entry point for the interactive product search demo."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from product_search import OptimizedInteractiveProductSearch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Interactive semantic product search demo")
    default_data_path = PROJECT_ROOT / "data" / "raw"
    default_artifacts_path = PROJECT_ROOT / "artifacts"

    parser.add_argument(
        "--data-path",
        type=Path,
        default=default_data_path,
        help="Path to the directory containing query.csv, product.csv, and label.csv",
    )
    parser.add_argument(
        "--artifacts-path",
        type=Path,
        default=default_artifacts_path,
        help="Directory for caching embeddings and session logs",
    )
    parser.add_argument(
        "--enable-evaluation",
        action="store_true",
        help="Enable MAP@10 computation if label.csv is available",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size for cross-encoder reranking",
    )
    parser.add_argument(
        "--cache-size",
        type=int,
        default=10_000,
        help="Maximum number of entries for the unified features cache",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=None,
        help="Optional path for the log file (defaults to artifacts directory)",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    search_system = OptimizedInteractiveProductSearch(
        data_path=args.data_path,
        enable_evaluation=args.enable_evaluation,
        batch_size=args.batch_size,
        cache_size=args.cache_size,
        artifacts_path=args.artifacts_path,
        log_path=args.log_path,
    )

    print("🚀" * 30)
    print("OPTIMIZED INTERACTIVE PRODUCT SEARCH SYSTEM")
    print("🚀" * 30)
    print(f"📊 Data path: {args.data_path}")
    print(f"💾 Artifacts path: {search_system.artifacts_path}")
    print(f"📊 Evaluation: {'Enabled' if search_system.enable_evaluation else 'Disabled'}")
    print(f"📦 Batch size: {search_system.batch_size}")
    print(f"💾 Cache size: {search_system.unified_features_cache.max_size}")
    print("-" * 80)

    session_count = 0

    try:
        while True:
            session_count += 1
            print(f"\n🔍 OPTIMIZED SESSION {session_count}")

            user_query = input("\nEnter search query (or 'quit' to exit): ").strip()
            if user_query.lower() in {"quit", "exit", "q"}:
                print("\n👋 Thanks for using the Optimized Search System!")
                if search_system.session_data:
                    print("\n📊 FINAL SESSION SUMMARY:")
                    print(f"🔍 Total searches: {len(search_system.session_data)}")
                    avg_iterations = sum(s["total_iterations"] for s in search_system.session_data) / len(
                        search_system.session_data
                    )
                    print(f"🔄 Average iterations: {avg_iterations:.1f}")
                    avg_cache_hit_rate = sum(
                        s.get("cache_hit_rate", 0) for s in search_system.session_data
                    ) / len(search_system.session_data)
                    print(f"🎯 Average cache hit rate: {avg_cache_hit_rate * 100:.1f}%")
                break

            if not user_query:
                print("⚠️ Please enter a valid query.")
                continue

            try:
                print(f"\n🎯 Processing optimized query: '{user_query}'")
                top_100_candidates = search_system.retrieve_top_100_optimized(user_query)
                final_recs = search_system.interactive_reranking_optimized(top_100_candidates, user_query)

                print("\n✅ Optimized search completed!")
                print(f"🎯 Final recommendations: {len(final_recs)}")
                print(f"💾 Final memory usage: {search_system.get_memory_usage():.1f} MB")
                print(f"📁 Session data: {search_system.artifacts_path / 'optimized_search_sessions.csv'}")

                search_system.cleanup_memory()

                search_again = input("\n🔄 Another search? (y/n, default=n): ").strip().lower()
                if search_again != "y":
                    print("\n👋 Thanks for using the system!")
                    break
            except KeyboardInterrupt:
                print("\n\n⚠️ Search interrupted.")
                break
            except Exception as exc:  # pragma: no cover - user-facing branch
                print(f"❌ Error: {exc}")
                print("Please try again.")
    finally:
        search_system.cleanup_memory()


if __name__ == "__main__":
    main()
