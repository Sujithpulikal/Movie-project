"""Measure hit@3 on a small hand-labeled set using both application rankers."""
import argparse
import asyncio

from gemini import Gemini, GeminiError, Settings
from main import SemanticSearch, keyword_search, load_catalog

QUERIES = [
    ("exact title", "Interstellar", "interstellar"),
    ("exact title", "Knives Out", "knives-out"),
    ("exact title", "Kiki's Delivery Service", "kikis-delivery-service"),
    ("paraphrase", "A rodent dreams of becoming a French chef", "ratatouille"),
    ("paraphrase", "An astronaut has to survive alone on the red planet", "the-martian"),
    ("paraphrase", "A boy chases his musical ambitions in the afterlife", "coco"),
    ("paraphrase", "An illusionist rivalry turns obsessive", "the-prestige"),
    ("paraphrase", "A man realizes his entire life is a TV production", "the-truman-show"),
    ("unrelated", "Kubernetes ingress YAML", None),
    ("unrelated", "quadratic polynomial factorization", None),
]


async def evaluate(keyword_only):
    movies, catalog_hash = load_catalog()
    gemini = None if keyword_only else Gemini(Settings.from_env())
    try:
        semantic = SemanticSearch(movies, catalog_hash, gemini) if gemini else None
        semantic_error = None
        if gemini:
            try:
                gemini.require_key()
            except GeminiError as exc:
                semantic_error = str(exc)
        hits = {"keyword": 0, "semantic": 0}
        expected_count = 0
        unrelated = []
        for category, query, expected in QUERIES:
            rankings = {"keyword": keyword_search(movies, query)}
            if semantic and semantic_error is None:
                try:
                    rankings["semantic"] = (await semantic.search(query))["results"]
                except GeminiError as exc:
                    semantic_error = str(exc)
            ids = {mode: [row["movie"].id for row in rows] for mode, rows in rankings.items()}
            if expected is None:
                unrelated.append((query, ids))
                continue
            expected_count += 1
            outcome = []
            for mode, found in ids.items():
                hit = expected in found
                hits[mode] += hit
                outcome.append(f"{mode} {'hit' if hit else 'miss'}")
            print(f"{category} | {query} | expected {expected} | {', '.join(outcome)}")

        print(f"\nKeyword hit@3: {hits['keyword']}/{expected_count}")
        if semantic:
            if semantic_error:
                print(f"Semantic hit@3 unavailable: {semantic_error}")
            else:
                print(f"Semantic hit@3: {hits['semantic']}/{expected_count}")
        print("\nUnrelated queries (excluded from hit@3)")
        for query, rankings in unrelated:
            for mode, found in rankings.items():
                print(f"  {query} | {mode}: {', '.join(found) or '(no matches)'}")
        return 1 if semantic_error else 0
    finally:
        if gemini:
            await gemini.http.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keyword-only", action="store_true", help="Skip Gemini calls.")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(evaluate(args.keyword_only)))
