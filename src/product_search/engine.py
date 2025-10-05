"""Core search engine for interactive product retrieval."""
from __future__ import annotations

import gc
import logging
import os
import pickle
import re
import string
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import CrossEncoder, SentenceTransformer, util

from .cache import MemoryOptimizedCache

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


def _ensure_file_handler(log_path: Path) -> None:
    """Attach a file handler to the module logger if not already present."""
    if any(
        isinstance(handler, logging.FileHandler)
        and Path(handler.baseFilename) == log_path
        for handler in logger.handlers
    ):
        return

    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(file_handler)


def _resolve_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


device = _resolve_device()


class OptimizedInteractiveProductSearch:
    """Interactive product search engine with semantic and structured signals."""

    def __init__(
        self,
        data_path: Union[str, Path],
        *,
        enable_evaluation: bool = False,
        batch_size: int = 128,
        cache_size: int = 10_000,
        artifacts_path: Optional[Union[str, Path]] = None,
        log_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.data_path = Path(data_path)
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data path '{self.data_path}' does not exist.")

        self.enable_evaluation = enable_evaluation
        self.device = device
        self.batch_size = batch_size

        self.artifacts_path = Path(artifacts_path) if artifacts_path else self.data_path.parent / "artifacts"
        self.artifacts_path.mkdir(parents=True, exist_ok=True)

        self.log_path = Path(log_path) if log_path else self.artifacts_path / "product_search_optimized.log"
        _ensure_file_handler(self.log_path)

        self.unified_features_cache = MemoryOptimizedCache(cache_size)
        self.cross_encoder_cache: Dict[Tuple[str, Tuple[int, ...]], List[float]] = {}

        self.performance_stats = {
            "cache_hits": 0,
            "cache_misses": 0,
            "total_cross_encoder_calls": 0,
            "batched_predictions": 0,
        }

        self.corpus_embeddings: torch.Tensor
        self.session_data: List[Dict[str, Union[str, float, int]]] = []

        logger.info("Using device: %s", self.device)

        self.load_datasets()
        self.initialize_models()
        self.setup_optimized_features_and_embeddings()

        logger.info("Optimized Interactive Product Search System initialized successfully")

    def load_datasets(self) -> None:
        """Load and preprocess datasets with memory optimization."""
        logger.info("Loading datasets with memory optimization...")

        dtype_map = {
            "query": "string",
            "product_name": "string",
            "product_description": "string",
            "product_features": "string",
        }

        query_path = self.data_path / "query.csv"
        product_path = self.data_path / "product.csv"
        label_path = self.data_path / "label.csv"

        self.query_df = pd.read_csv(query_path, sep="\t", dtype=dtype_map)
        self.product_df = pd.read_csv(product_path, sep="\t", index_col="product_id", dtype=dtype_map)

        if self.enable_evaluation and label_path.exists():
            self.label_df = pd.read_csv(label_path, sep="\t")
        elif self.enable_evaluation:
            logger.warning("Evaluation requested but 'label.csv' not found; disabling evaluation mode.")
            self.enable_evaluation = False

        self.product_df = self.product_df.copy()
        logger.info("Preprocessing product texts...")
        self.product_df["text"] = (
            self.product_df["product_name"].astype(str)
            + " "
            + self.product_df["product_description"].fillna("").astype(str)
        )

        translator = str.maketrans("", "", string.punctuation)
        self.product_df["text"] = self.product_df["text"].apply(
            lambda x: re.sub(r"\d+", "", x.translate(translator)).lower().strip().replace("  ", " ")
        )

        logger.info("Loaded %s products with optimized memory usage", len(self.product_df))

    def initialize_models(self) -> None:
        """Initialize sentence-transformer models with optimized settings."""
        logger.info("Initializing models with optimization...")

        self.biencoder = SentenceTransformer("multi-qa-MiniLM-L6-cos-v1").to(self.device)
        self.crossencoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.biencoder.max_seq_length = 512

        if hasattr(self.biencoder, "half") and self.device == "cuda":
            self.biencoder = self.biencoder.half()

        logger.info("Models initialized with optimizations")

    def setup_optimized_features_and_embeddings(self) -> None:
        """Setup embeddings and structured features with optimization."""
        logger.info("Setting up optimized features and embeddings...")
        self.load_or_compute_embeddings()
        self.setup_sparse_structured_features()
        logger.info("Optimized features and embeddings setup complete")

    def load_or_compute_embeddings(self) -> None:
        """Load cached embeddings or compute them with batching."""
        embeddings_path = self.artifacts_path / "corpus_embeddings_optimized.pkl"

        if embeddings_path.exists():
            logger.info("Loading cached optimized embeddings...")
            try:
                with embeddings_path.open("rb") as file:
                    embeddings_data = pickle.load(file)
                    self.corpus_embeddings = torch.tensor(embeddings_data).to(self.device)
                logger.info("Cached embeddings loaded successfully")
                return
            except Exception as exc:  # pragma: no cover - logging branch
                logger.warning("Failed to load cached embeddings: %s. Recomputing...", exc)

        logger.info("Computing embeddings with batching...")
        texts = self.product_df["text"].tolist()
        all_embeddings: List[torch.Tensor] = []

        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i : i + self.batch_size]
            batch_embeddings = self.biencoder.encode(
                batch_texts,
                convert_to_tensor=True,
                show_progress_bar=i == 0,
                batch_size=32,
            )
            all_embeddings.append(batch_embeddings.cpu())

            if i % (self.batch_size * 4) == 0:
                gc.collect()
                if self.device == "cuda":
                    torch.cuda.empty_cache()

        self.corpus_embeddings = torch.cat(all_embeddings, dim=0).to(self.device)

        try:
            with embeddings_path.open("wb") as file:
                pickle.dump(self.corpus_embeddings.cpu().numpy(), file)
            logger.info("Embeddings cached successfully")
        except Exception as exc:  # pragma: no cover - logging branch
            logger.warning("Failed to cache embeddings: %s", exc)

    def setup_sparse_structured_features(self) -> None:
        """Setup structured features using sparse matrices for memory efficiency."""
        logger.info("Setting up sparse structured features...")
        self.extract_enhanced_attributes()
        self.create_sparse_attribute_matrices()
        logger.info("Sparse structured features setup complete")

    def extract_enhanced_attributes(self) -> None:
        logger.info("Extracting enhanced attributes...")

        self.product_df["brand"] = self.product_df["product_name"].str.split().str[0].fillna("unknown")
        self.extract_optimized_price_ranges()
        self.extract_optimized_categories()
        self.extract_optimized_product_features()

        self.attributes = ["brand", "price_range", "category", "material", "color"]

        self.attribute_values: Dict[str, List[str]] = {}
        for attr in self.attributes:
            value_counts = self.product_df[attr].value_counts()
            top_n = 30 if attr == "brand" else 20 if attr == "category" else 15
            self.attribute_values[attr] = value_counts.head(top_n).index.tolist()

        logger.info("Enhanced attributes extracted")

    def extract_optimized_price_ranges(self) -> None:
        try:
            if "average_rating" in self.product_df.columns:
                ratings = self.product_df["average_rating"].fillna(self.product_df["average_rating"].median())
                low_threshold = ratings.quantile(0.33)
                high_threshold = ratings.quantile(0.67)

                conditions = [ratings <= low_threshold, ratings >= high_threshold]
                choices = ["Low", "High"]

                self.product_df["price_range"] = np.select(conditions, choices, default="Medium")
            else:
                np.random.seed(42)
                name_lengths = self.product_df["product_name"].str.len()
                desc_lengths = self.product_df["product_description"].fillna("").str.len()

                combined_score = (name_lengths + desc_lengths * 0.1)
                combined_score = combined_score / combined_score.max()

                self.product_df["price_range"] = pd.cut(
                    combined_score, bins=3, labels=["Low", "Medium", "High"]
                ).astype(str)
        except Exception as exc:  # pragma: no cover - logging branch
            logger.error("Error in price range extraction: %s", exc)
            np.random.seed(42)
            self.product_df["price_range"] = np.random.choice(["Low", "Medium", "High"], len(self.product_df))

    def extract_optimized_categories(self) -> None:
        category_keywords = {
            "electronics": [
                "electronic",
                "phone",
                "computer",
                "laptop",
                "tablet",
                "camera",
                "headphone",
                "speaker",
                "tv",
                "monitor",
            ],
            "clothing": [
                "shirt",
                "pants",
                "dress",
                "shoe",
                "jacket",
                "coat",
                "jeans",
                "sweater",
                "clothing",
                "apparel",
            ],
            "home": ["furniture", "kitchen", "bed", "table", "chair", "lamp", "decor", "home", "house"],
            "books": ["book", "novel", "textbook", "guide", "manual", "reading", "literature"],
            "sports": ["sport", "fitness", "exercise", "gym", "outdoor", "bike", "ball", "equipment"],
            "beauty": ["beauty", "cosmetic", "makeup", "skincare", "perfume", "hair", "nail"],
            "toys": ["toy", "game", "play", "children", "kid", "doll", "puzzle"],
            "automotive": ["car", "auto", "vehicle", "tire", "engine", "parts"],
            "health": ["health", "medical", "vitamin", "supplement", "medicine", "wellness"],
        }

        text_series = (
            self.product_df["product_name"] + " " + self.product_df["product_description"].fillna("")
        ).str.lower()

        categories: List[str] = []
        for text in text_series:
            best_category = "other"
            max_score = 0

            for category, keywords in category_keywords.items():
                score = sum(1 for keyword in keywords if keyword in text)
                if score > max_score:
                    max_score = score
                    best_category = category

            categories.append(best_category)

        self.product_df["category"] = categories

    def extract_optimized_product_features(self) -> None:
        self.product_df["material"] = "unknown"
        self.product_df["color"] = "unknown"

        if "product_features" in self.product_df.columns:
            materials = [
                "cotton",
                "polyester",
                "leather",
                "wood",
                "metal",
                "plastic",
                "glass",
                "ceramic",
                "steel",
                "aluminum",
            ]
            colors = [
                "black",
                "white",
                "red",
                "blue",
                "green",
                "yellow",
                "pink",
                "purple",
                "brown",
                "gray",
                "grey",
                "silver",
                "gold",
            ]

            features_text = self.product_df["product_features"].fillna("").str.lower()

            for material in materials:
                mask = features_text.str.contains(material, na=False)
                self.product_df.loc[mask, "material"] = material

            for color in colors:
                mask = features_text.str.contains(color, na=False)
                self.product_df.loc[mask, "color"] = color

    def create_sparse_attribute_matrices(self) -> None:
        logger.info("Creating sparse attribute matrices...")

        self.sparse_attribute_matrices: Dict[str, csr_matrix] = {}
        self.attribute_dimensions: Dict[str, Tuple[int, int]] = {}

        total_dim = 0

        for attr in self.attributes:
            n_values = len(self.attribute_values[attr])
            self.attribute_dimensions[attr] = (total_dim, total_dim + n_values)

            rows: List[int] = []
            cols: List[int] = []
            data: List[float] = []

            for idx, product_value in enumerate(self.product_df[attr]):
                if product_value in self.attribute_values[attr]:
                    value_idx = self.attribute_values[attr].index(product_value)
                    rows.append(idx)
                    cols.append(value_idx)
                    data.append(1.0)

            sparse_matrix = csr_matrix(
                (data, (rows, cols)),
                shape=(len(self.product_df), n_values),
                dtype=np.float32,
            )

            self.sparse_attribute_matrices[attr] = sparse_matrix
            total_dim += n_values

        self.combined_sparse_matrix = hstack(
            [self.sparse_attribute_matrices[attr] for attr in self.attributes], format="csr"
        )

        logger.info("Sparse matrices created. Total dimension: %s", total_dim)

    def get_cached_unified_features(self, product_indices: List[int]) -> np.ndarray:
        cache_key = tuple(sorted(product_indices))
        cached_features = self.unified_features_cache.get(cache_key)
        if cached_features is not None:
            self.performance_stats["cache_hits"] += 1
            return cached_features

        self.performance_stats["cache_misses"] += 1
        unified_features = self.create_optimized_unified_features(product_indices)
        self.unified_features_cache.put(cache_key, unified_features)
        return unified_features

    def create_optimized_unified_features(self, product_indices: List[int]) -> np.ndarray:
        semantic_embeddings = self.corpus_embeddings[product_indices].cpu().numpy()

        sparse_structured = self.combined_sparse_matrix[product_indices]
        structured_embeddings = sparse_structured.toarray().astype(np.float32)

        semantic_norms = np.linalg.norm(semantic_embeddings, axis=1, keepdims=True)
        semantic_norm = semantic_embeddings / (semantic_norms + 1e-8)

        structured_norms = np.linalg.norm(structured_embeddings, axis=1, keepdims=True)
        structured_norm = structured_embeddings / (structured_norms + 1e-8)

        unified_features = np.concatenate([semantic_norm, 0.4 * structured_norm], axis=1)
        return unified_features.astype(np.float32)

    def retrieve_top_100_optimized(self, query: str) -> List[Tuple[int, float]]:
        logger.info("Stage 1: Optimized retrieval for query: '%s'", query)

        query_embedding = self.biencoder.encode(query, convert_to_tensor=True).to(self.device)
        hits = util.semantic_search(query_embedding, self.corpus_embeddings, top_k=500)[0]

        cross_scores = self.batched_cross_encoder_predict(query, hits)
        for idx, score in enumerate(cross_scores):
            hits[idx]["score"] = score

        sorted_hits = sorted(hits, key=lambda hit: hit["score"], reverse=True)
        result = [(hit["corpus_id"], hit["score"]) for hit in sorted_hits[:100]]
        logger.info("Retrieved %s candidates from optimized Stage 1", len(result))
        return result

    def batched_cross_encoder_predict(self, query: str, hits: List[Dict]) -> List[float]:
        cache_key = (query, tuple(hit["corpus_id"] for hit in hits))
        if cache_key in self.cross_encoder_cache:
            return self.cross_encoder_cache[cache_key]

        cross_inputs = [[query, self.product_df["text"].iloc[hit["corpus_id"]]] for hit in hits]

        all_scores: List[float] = []
        for i in range(0, len(cross_inputs), self.batch_size):
            batch_inputs = cross_inputs[i : i + self.batch_size]
            batch_scores = self.crossencoder.predict(batch_inputs)
            all_scores.extend(batch_scores)
            self.performance_stats["batched_predictions"] += 1

        self.performance_stats["total_cross_encoder_calls"] += len(cross_inputs)

        if len(self.cross_encoder_cache) < 100:
            self.cross_encoder_cache[cache_key] = all_scores

        return all_scores

    def compute_optimized_information_gain(self, active_indices: List[int], attribute: str) -> float:
        if len(active_indices) <= 1:
            return 0.0

        try:
            attr_values = self.product_df.iloc[active_indices][attribute].values
            unique_values, counts = np.unique(attr_values, return_counts=True)

            if len(unique_values) <= 1:
                return 0.0

            total = len(attr_values)
            probabilities = counts / total
            entropy_before = -np.sum(probabilities * np.log2(probabilities))
            entropy_after = 0.0
            ig = entropy_before - entropy_after
            normalized_ig = ig / np.log2(len(unique_values)) if len(unique_values) > 1 else 0.0
            return float(normalized_ig)
        except Exception as exc:  # pragma: no cover - logging branch
            logger.error("Error computing optimized IG for attribute %s: %s", attribute, exc)
            return 0.0

    def display_products_optimized(
        self,
        product_indices: List[int],
        scores: List[float],
        focus_vector: np.ndarray,
        unified_features: np.ndarray,
        top_k: int = 5,
    ) -> None:
        del focus_vector  # input kept for signature compatibility
        del unified_features

        print(f"\n{'=' * 100}")
        print(f"🎯 TOP {top_k} RECOMMENDED PRODUCTS:")
        print(f"{'=' * 100}")

        for i in range(min(top_k, len(product_indices))):
            idx = product_indices[i]
            product_id = self.product_df.index[idx]
            product = self.product_df.iloc[idx]

            print(f"\n{i + 1}. 📦 Product ID: {product_id}")
            print(f"   📛 Name: {product['product_name']}")
            print(f"   🏷️ Brand: {product['brand']}")
            print(f"   📂 Category: {product['category']}")
            print(f"   💰 Price Range: {product['price_range']}")
            print(f"   🎨 Material: {product['material']}")
            print(f"   🌈 Color: {product['color']}")
            print(f"   ⭐ Relevance Score: {scores[i]:.4f}")

            if "average_rating" in self.product_df.columns and pd.notna(product.get("average_rating")):
                print(f"   📊 Rating: {product['average_rating']:.1f}")

            description = str(product["product_description"])[:200]
            print(f"   📝 Description: {description}...")
            print("-" * 100)

    def get_optimized_user_feedback(self, product_indices: List[int], top_k: int = 5) -> Dict[str, List[int]]:
        print(f"\n{'🔮' * 20} FEEDBACK TIME {'🔮' * 20}")
        print("Please provide feedback on the products shown above:")

        while True:
            print(f"\n{'=' * 60}")
            print("📋 FEEDBACK OPTIONS:")
            print("1. 👍 Products you LIKE (comma-separated numbers)")
            print("2. 👎 Products you DISLIKE (comma-separated numbers)")
            print("3. 🤷 Products you're NEUTRAL about")
            print("4. ⏭️ Skip feedback for this iteration")
            print("5. 🔄 Re-examine products")
            print(f"{'=' * 60}")

            choice = input("Choose an option (1-5): ").strip()

            if choice == "5":
                dummy_scores = [1.0] * len(product_indices)
                dummy_features = np.zeros((len(product_indices), 10))
                self.display_products_optimized(
                    product_indices, dummy_scores, np.zeros(10), dummy_features, top_k
                )
                continue
            if choice == "4":
                return {"positive": [], "negative": [], "neutral": []}

            feedback = {"positive": [], "negative": [], "neutral": []}

            if choice in ["1", "2", "3"]:
                prompts = {
                    "1": "👍 Products you LIKE",
                    "2": "👎 Products you DISLIKE",
                    "3": "🤷 Products you're NEUTRAL about",
                }
                keys = {"1": "positive", "2": "negative", "3": "neutral"}

                product_input = input(f"{prompts[choice]}: ").strip()
                if product_input:
                    try:
                        product_nums = [int(value.strip()) for value in product_input.split(",")]
                        valid_products = [
                            product_indices[num - 1]
                            for num in product_nums
                            if 1 <= num <= min(top_k, len(product_indices))
                        ]
                        feedback[keys[choice]] = valid_products

                        if valid_products:
                            print(f"✅ Recorded {len(valid_products)} products as {keys[choice]}")
                    except ValueError:
                        print("❌ Invalid format. Use comma-separated numbers (e.g., 1,3,5)")
                        continue

            total_feedback = sum(len(values) for values in feedback.values())
            if total_feedback > 0:
                print(f"\n✅ Feedback Summary: {total_feedback} products marked")
                confirm = input("Confirm this feedback? (y/n, default=y): ").strip().lower()
                if confirm != "n":
                    return feedback
            else:
                return feedback

    def ask_optimized_attribute_question(self, attribute: str, active_indices: List[int]) -> Optional[str]:
        active_values = self.product_df.iloc[active_indices][attribute].values
        unique_values, counts = np.unique(active_values, return_counts=True)

        if len(unique_values) <= 1:
            return None

        sorted_indices = np.argsort(-counts)
        sorted_values = unique_values[sorted_indices]
        sorted_counts = counts[sorted_indices]

        print(f"\n{'🎯' * 25}")
        print(f"ATTRIBUTE FOCUS: {attribute.upper().replace('_', ' ')}")
        print(f"{'🎯' * 25}")
        print("Help us narrow down your search by selecting your preference:")

        for i, (value, count) in enumerate(zip(sorted_values, sorted_counts), 1):
            percentage = (count / len(active_indices)) * 100
            print(f"  {i}. {value} ({count} products, {percentage:.1f}%)")

        print(f"  {len(sorted_values) + 1}. ❓ Any/No preference")
        print(f"  {len(sorted_values) + 2}. ⏭️ Skip this question")

        while True:
            try:
                choice = input(f"Your choice (1-{len(sorted_values) + 2}): ").strip()
                choice_num = int(choice)

                if 1 <= choice_num <= len(sorted_values):
                    selected_value = sorted_values[choice_num - 1]
                    print(f"✅ Selected: {selected_value}")
                    return str(selected_value)
                if choice_num == len(sorted_values) + 1:
                    print("❓ No preference selected")
                    return None
                if choice_num == len(sorted_values) + 2:
                    print("⏭️ Question skipped")
                    return "SKIP"
                print(f"❌ Please enter a number between 1 and {len(sorted_values) + 2}")
            except ValueError:
                print("❌ Please enter a valid number")

    def filter_by_attribute_optimized(
        self, active_indices: List[int], attribute: str, value: Optional[str]
    ) -> List[int]:
        if value is None or value == "SKIP":
            return active_indices

        mask = self.product_df.iloc[active_indices][attribute] == value
        filtered = [active_indices[i] for i, keep in enumerate(mask) if keep]

        logger.info(
            "Filtered by %s=%s: %s -> %s products", attribute, value, len(active_indices), len(filtered)
        )
        return filtered

    def calculate_map_at_10_optimized(self, query: str, retrieved_product_ids: List[int]) -> Optional[float]:
        if not self.enable_evaluation:
            return None

        query_mask = self.query_df["query"].str.lower() == query.lower()
        query_matches = self.query_df[query_mask]

        if query_matches.empty:
            return None

        query_id = query_matches["query_id"].iloc[0]
        relevant_mask = (self.label_df["query_id"] == query_id) & (self.label_df["label"] == "Exact")
        relevant = set(self.label_df[relevant_mask]["product_id"])

        if not relevant:
            return 0.0

        score = 0.0
        num_hits = 0.0
        actual_product_ids = [self.product_df.index[idx] for idx in retrieved_product_ids[:10]]

        for i, product_id in enumerate(actual_product_ids):
            if product_id in relevant:
                num_hits += 1.0
                score += num_hits / (i + 1.0)

        return score / min(len(relevant), 10)

    def save_optimized_session_data(
        self,
        query: str,
        final_recommendations: List[int],
        total_iterations: int,
        user_feedback_count: int,
    ) -> None:
        try:
            session_record = {
                "timestamp": datetime.now().isoformat(),
                "query": query,
                "total_iterations": total_iterations,
                "feedback_count": user_feedback_count,
                "final_recommendations_count": len(final_recommendations),
                "top_3_products": str([self.product_df.index[idx] for idx in final_recommendations[:3]]),
                "cache_hits": self.performance_stats["cache_hits"],
                "cache_misses": self.performance_stats["cache_misses"],
                "cache_hit_rate": self.performance_stats["cache_hits"]
                / (self.performance_stats["cache_hits"] + self.performance_stats["cache_misses"] + 1e-6),
                "cross_encoder_calls": self.performance_stats["total_cross_encoder_calls"],
                "batched_predictions": self.performance_stats["batched_predictions"],
            }

            self.session_data.append(session_record)

            session_df = pd.DataFrame(self.session_data)
            session_log_path = self.artifacts_path / "optimized_search_sessions.csv"
            session_df.to_csv(session_log_path, index=False)
            logger.info("Optimized session data saved for query: %s", query)
        except Exception as exc:  # pragma: no cover - logging branch
            logger.error("Error saving optimized session data: %s", exc)

    def print_performance_stats(self) -> None:
        stats = self.performance_stats
        print(f"\n{'📊' * 20} PERFORMANCE STATS {'📊' * 20}")
        print(
            "🎯 Cache Hit Rate: %s/%s (%.1f%%)"
            % (
                stats["cache_hits"],
                stats["cache_hits"] + stats["cache_misses"],
                stats["cache_hits"] / (stats["cache_hits"] + stats["cache_misses"] + 1e-6) * 100,
            )
        )
        print(f"🚀 Cross-encoder Calls: {stats['total_cross_encoder_calls']}")
        print(f"📦 Batched Predictions: {stats['batched_predictions']}")
        print(f"💾 Memory Usage: {self.get_memory_usage():.1f} MB")
        print(f"{'📊' * 60}")

    def get_memory_usage(self) -> float:
        import psutil

        process = psutil.Process(os.getpid())
        return process.memory_info().rss / 1024 / 1024

    def interactive_reranking_optimized(
        self, initial_candidates: List[Tuple[int, float]], query: str
    ) -> List[int]:
        logger.info("Starting optimized Stage 2: Interactive Reranking")

        candidate_indices = [idx for idx, _score in initial_candidates]
        initial_scores = [score for _idx, score in initial_candidates]
        del initial_scores  # kept for potential future use

        query_embedding = self.biencoder.encode(query, convert_to_tensor=True).cpu().numpy()
        unified_features = self.get_cached_unified_features(candidate_indices)

        centroid = np.mean(unified_features, axis=0)
        alpha = 0.7
        focus_vector = alpha * centroid + (1 - alpha) * np.pad(
            query_embedding, (0, len(centroid) - len(query_embedding)), "constant"
        )

        active_indices = candidate_indices.copy()
        iteration = 0
        max_iterations = 5
        min_candidates = 15
        user_feedback_count = 0

        print(f"\n{'🚀' * 25}")
        print("STAGE 2: OPTIMIZED INTERACTIVE RERANKING")
        print(f"{'🚀' * 25}")
        print(f"📊 Starting with {len(active_indices)} candidates")

        while iteration < max_iterations and len(active_indices) > min_candidates:
            print(f"\n{'⚡' * 20} ITERATION {iteration + 1}/{max_iterations} {'⚡' * 20}")
            print(f"🎯 Active candidates: {len(active_indices)}")

            active_features = self.get_cached_unified_features(active_indices)
            distances = np.linalg.norm(active_features - focus_vector, axis=1)
            sorted_indices = np.argsort(distances)

            ranked_indices = [active_indices[i] for i in sorted_indices]
            ranked_scores = [1.0 / (1.0 + distances[i]) for i in sorted_indices]

            self.display_products_optimized(ranked_indices, ranked_scores, focus_vector, active_features, top_k=5)

            feedback = self.get_optimized_user_feedback(ranked_indices, top_k=5)

            if feedback["positive"] or feedback["negative"]:
                user_feedback_count += 1

            if feedback["positive"] or feedback["negative"]:
                pos_indices = [active_indices.index(idx) for idx in feedback["positive"] if idx in active_indices]
                neg_indices = [active_indices.index(idx) for idx in feedback["negative"] if idx in active_indices]

                if pos_indices or neg_indices:
                    pos_mean = (
                        np.mean(active_features[pos_indices], axis=0) if pos_indices else np.zeros_like(focus_vector)
                    )
                    neg_mean = (
                        np.mean(active_features[neg_indices], axis=0) if neg_indices else np.zeros_like(focus_vector)
                    )

                    momentum = 0.3
                    focus_vector = (1 - momentum) * focus_vector + momentum * (pos_mean - 0.5 * neg_mean)
                    print("✅ Focus vector updated based on feedback!")

            ig_scores = {attr: self.compute_optimized_information_gain(active_indices, attr) for attr in self.attributes}
            meaningful_attrs = {k: v for k, v in ig_scores.items() if v > 0.01}

            if meaningful_attrs:
                best_attr = max(meaningful_attrs.items(), key=lambda item: item[1])[0]
                print(f"\n🎯 Most informative attribute: {best_attr} (IG: {ig_scores[best_attr]:.3f})")

                user_answer = self.ask_optimized_attribute_question(best_attr, active_indices)

                if user_answer and user_answer != "SKIP":
                    new_active = self.filter_by_attribute_optimized(active_indices, best_attr, user_answer)
                    if len(new_active) >= 5:
                        active_indices = new_active
                        print(f"✅ Filtered to {len(active_indices)} products")
                    else:
                        print(f"⚠️ Would leave too few products ({len(new_active)}). Keeping current set.")
            else:
                print(
                    f"\n⚠️ No highly informative attributes remaining (max IG: {max(ig_scores.values()) if ig_scores else 0:.3f})"
                )

            iteration += 1

            if iteration % 2 == 0:
                self.print_performance_stats()

            if iteration < max_iterations and len(active_indices) > min_candidates:
                print(f"\n{'🎯' * 15}")
                print(f"Progress: {iteration}/{max_iterations} iterations, {len(active_indices)} candidates")
                continue_choice = input("Continue refining? (y/n/auto, default=y): ").strip().lower()
                if continue_choice == "n":
                    break
                if continue_choice == "auto":
                    print("🚀 Auto-continuing...")

            logger.info("Optimized iteration %s completed. Active: %s", iteration, len(active_indices))

        print(f"\n{'🏆' * 30}")
        print("FINAL OPTIMIZED RECOMMENDATIONS")
        print(f"{'🏆' * 30}")

        final_features = self.get_cached_unified_features(active_indices)
        final_distances = np.linalg.norm(final_features - focus_vector, axis=1)
        final_sorted_indices = np.argsort(final_distances)

        final_ranked_indices = [active_indices[i] for i in final_sorted_indices]
        final_scores = [1.0 / (1.0 + final_distances[i]) for i in final_sorted_indices]

        self.display_products_optimized(final_ranked_indices, final_scores, focus_vector, final_features, top_k=10)
        self.print_performance_stats()

        if self.enable_evaluation:
            map_score = self.calculate_map_at_10_optimized(query, final_ranked_indices)
            print(f"\n📊 MAP@10: {map_score:.4f}" if map_score is not None else "\n📊 MAP@10: Not available")

        self.save_optimized_session_data(query, final_ranked_indices, iteration, user_feedback_count)
        logger.info("Optimized interactive reranking completed. Final: %s", len(final_ranked_indices))

        return final_ranked_indices[:10]

    def cleanup_memory(self) -> None:
        self.unified_features_cache.clear()
        self.cross_encoder_cache.clear()
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()

        logger.info("Memory cleanup completed")
