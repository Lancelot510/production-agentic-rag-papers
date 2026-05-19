"""Bootstrap or extend the arXiv paper corpus for a given category.

Idempotent and resumable. By default, papers already stored in Postgres with
``pdf_processed=True`` are skipped, so re-runs only add net-new papers.

Modes
-----
    Default          : fetch + parse + index until --target-count new papers added
    --reprocess      : re-download, re-parse, re-index even for already-processed papers
    --repair-missing-embeddings :
                       skip arXiv entirely. Find papers in Postgres with no chunks
                       in OpenSearch and re-index just those. Useful after a Jina
                       429 left papers orphaned.

Resilience
----------
- arXiv 429 / timeout: retried with growing backoff (60s, 120s, 180s for 429).
- Jina 429: each paper retried up to 4× with 30s/60s/90s backoff.
- Existing chunks for a paper are only deleted on the first indexing attempt,
  so a Jina failure never leaves a paper with no chunks AND no retry chance.

Examples
--------
    # Initial build: 100 cs.AI papers
    python scripts/build_corpus.py --category cs.AI --target-count 100

    # Gentler settings if you keep hitting rate limits
    python scripts/build_corpus.py --category cs.AI --target-count 50 \\
        --batch-size 10 --inter-paper-delay 3.0

    # Extend the corpus with another category
    python scripts/build_corpus.py --category cs.LG --target-count 50
    python scripts/build_corpus.py --category stat.ML --target-count 50

    # Repair papers that have no embeddings (e.g. after a Jina 429 crash)
    python scripts/build_corpus.py --category cs.AI --target-count 1 \\
        --repair-missing-embeddings

    # Force-reprocess everything in the DB
    python scripts/build_corpus.py --category cs.AI --target-count 100 --reprocess

Run from the repo root with the project's environment active so ``.env`` is
picked up and ``src.*`` imports resolve.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path
from typing import List, Set

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from sqlalchemy import select

from src.db.factory import make_database
from src.exceptions import ArxivAPIException, ArxivAPITimeoutError
from src.models.paper import Paper
from src.schemas.arxiv.paper import ArxivPaper
from src.services.arxiv.factory import make_arxiv_client
from src.services.indexing.factory import make_hybrid_indexing_service
from src.services.metadata_fetcher import make_metadata_fetcher
from src.services.opensearch.factory import make_opensearch_client_fresh
from src.services.pdf_parser.factory import make_pdf_parser_service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("build_corpus")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def already_processed_ids(session, candidate_ids: List[str]) -> Set[str]:
    """Return the subset of candidate_ids already in Postgres with pdf_processed=True."""
    if not candidate_ids:
        return set()
    stmt = select(Paper.arxiv_id).where(
        Paper.arxiv_id.in_(candidate_ids),
        Paper.pdf_processed.is_(True),
    )
    return set(session.scalars(stmt).all())


def serialize_paper_for_indexing(paper: Paper) -> dict:
    return {
        "id": str(paper.id),
        "arxiv_id": paper.arxiv_id,
        "title": paper.title,
        "authors": paper.authors,
        "abstract": paper.abstract,
        "categories": paper.categories,
        "published_date": paper.published_date,
        "raw_text": paper.raw_text,
        "sections": paper.sections,
    }


async def fetch_page_with_retry(
    arxiv_client,
    query: str,
    start: int,
    batch_size: int,
    max_attempts: int = 5,
) -> List[ArxivPaper]:
    """Fetch one arXiv page with retry on timeout and 429.

    arXiv 429s get long backoff because the WAF lockout extends every time
    you retry too aggressively. Other transient errors get a shorter wait.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            return await arxiv_client.fetch_papers_with_query(
                search_query=query,
                max_results=batch_size,
                start=start,
                sort_by="submittedDate",
                sort_order="descending",
            )
        except ArxivAPIException as e:
            is_rate_limited = "429" in str(e)
            if attempt == max_attempts:
                logger.error(f"arXiv fetch failed after {max_attempts} attempts: {e}")
                raise
            wait = 60.0 * attempt if is_rate_limited else 10.0 * attempt
            logger.warning(
                f"arXiv {'429 rate limit' if is_rate_limited else 'error'} "
                f"(attempt {attempt}/{max_attempts}); sleeping {wait:.0f}s"
            )
            await asyncio.sleep(wait)
        except ArxivAPITimeoutError:
            if attempt == max_attempts:
                raise
            wait = 10.0 * attempt
            logger.warning(f"arXiv timeout (attempt {attempt}/{max_attempts}); sleeping {wait:.0f}s")
            await asyncio.sleep(wait)
    return []


async def index_paper_with_retry(
    indexer,
    opensearch_client,
    paper_dict: dict,
    replace_existing: bool,
    max_attempts: int = 4,
) -> dict:
    """Index a single paper, retrying on indexing errors (typically Jina 429).

    Critically, existing chunks are only deleted on the FIRST attempt — so if
    the embedding step keeps failing, the paper still has its previous chunks
    (or, for a brand-new paper, ends up cleanly unindexed instead of orphaned).
    """
    arxiv_id = paper_dict["arxiv_id"]
    last_stats: dict = {"chunks_created": 0, "chunks_indexed": 0, "errors": 1}

    for attempt in range(1, max_attempts + 1):
        if attempt == 1 and replace_existing:
            opensearch_client.delete_paper_chunks(arxiv_id)

        stats = await indexer.index_paper(paper_dict)
        last_stats = stats

        if stats["errors"] == 0 and stats["chunks_indexed"] > 0:
            return stats

        if attempt < max_attempts:
            wait = 30.0 * attempt  # 30s, 60s, 90s — lets Jina's per-minute quota reset
            logger.warning(
                f"Indexing {arxiv_id} had errors (attempt {attempt}/{max_attempts}); "
                f"sleeping {wait:.0f}s before retry"
            )
            await asyncio.sleep(wait)

    logger.error(f"Giving up on {arxiv_id} after {max_attempts} attempts.")
    return last_stats


def find_papers_missing_embeddings(session, opensearch_client) -> List[Paper]:
    """Find papers that are processed in Postgres but have zero chunks in OpenSearch."""
    processed = list(session.scalars(select(Paper).where(Paper.pdf_processed.is_(True))))
    missing = []
    for p in processed:
        try:
            count = opensearch_client.client.count(
                index=opensearch_client.index_name,
                body={"query": {"term": {"arxiv_id": p.arxiv_id}}},
            )["count"]
            if count == 0:
                missing.append(p)
        except Exception as e:
            logger.warning(f"Couldn't check chunk count for {p.arxiv_id}: {e}")
    return missing


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

async def build_corpus(
    category: str,
    target_count: int,
    batch_size: int,
    reprocess: bool,
    inter_paper_delay: float,
    repair_missing_embeddings: bool,
) -> None:
    arxiv_client = make_arxiv_client()
    pdf_parser = make_pdf_parser_service()
    database = make_database()
    metadata_fetcher = make_metadata_fetcher(arxiv_client, pdf_parser)
    opensearch_client = make_opensearch_client_fresh()
    indexer = make_hybrid_indexing_service()

    setup = opensearch_client.setup_indices(force=False)
    logger.info(f"OpenSearch index/RRF pipeline ensured: {setup}")

    # Repair mode: skip arXiv entirely; just reindex papers missing embeddings.
    if repair_missing_embeddings:
        with database.get_session() as session:
            missing = find_papers_missing_embeddings(session, opensearch_client)
            logger.info(f"Found {len(missing)} paper(s) needing re-index.")
            repaired = 0
            for p in missing:
                paper_dict = serialize_paper_for_indexing(p)
                stats = await index_paper_with_retry(
                    indexer,
                    opensearch_client,
                    paper_dict,
                    replace_existing=False,
                )
                if stats["errors"] == 0 and stats["chunks_indexed"] > 0:
                    repaired += 1
                    logger.info(f"Repaired {p.arxiv_id}: {stats['chunks_indexed']} chunks")
                await asyncio.sleep(inter_paper_delay)
            logger.info(f"Repair complete: {repaired}/{len(missing)} papers re-indexed.")
        return

    query = f"cat:{category}"
    added = 0
    offset = 0
    pages_without_progress = 0
    max_empty_pages = 3
    safety_offset_cap = max(target_count * 20, 500)

    while added < target_count and offset < safety_offset_cap:
        logger.info(
            f"arXiv page: query={query!r} start={offset} size={batch_size} "
            f"(progress {added}/{target_count})"
        )

        try:
            papers: List[ArxivPaper] = await fetch_page_with_retry(
                arxiv_client, query=query, start=offset, batch_size=batch_size
            )
        except (ArxivAPITimeoutError, ArxivAPIException) as e:
            logger.error(
                f"Giving up on this page (offset={offset}) after retries: {e}. "
                f"Already-added papers ({added}) are safe in Postgres + OpenSearch."
            )
            break

        if not papers:
            logger.warning("arXiv returned 0 results — assuming category exhausted.")
            break

        with database.get_session() as session:
            if reprocess:
                new_papers = papers
            else:
                skip = already_processed_ids(session, [p.arxiv_id for p in papers])
                new_papers = [p for p in papers if p.arxiv_id not in skip]
                if skip:
                    logger.info(
                        f"Skipping {len(skip)} already-processed; {len(new_papers)} new on this page"
                    )

            if not new_papers:
                pages_without_progress += 1
                if pages_without_progress >= max_empty_pages:
                    logger.warning(
                        f"{max_empty_pages} consecutive pages produced no new papers — stopping."
                    )
                    break
                offset += batch_size
                continue
            pages_without_progress = 0

            # Step 1: download + parse PDFs for the filtered subset.
            # We deliberately call into the MetadataFetcher's batch helpers instead of
            # fetch_and_process_papers(), which would re-query arXiv with its own params.
            pdf_results = await metadata_fetcher._process_pdfs_batch(new_papers)

            # Step 2: persist to Postgres (this commits internally).
            metadata_fetcher._store_papers_to_db(
                new_papers, pdf_results.get("parsed_papers", {}), session
            )

            # Step 3: reload fresh Paper rows so we have IDs + sections JSON.
            stored = list(
                session.scalars(
                    select(Paper).where(Paper.arxiv_id.in_([p.arxiv_id for p in new_papers]))
                )
            )
            to_index = [serialize_paper_for_indexing(p) for p in stored if p.pdf_processed]

            if not to_index:
                logger.warning("No papers in this batch parsed successfully; advancing.")
                offset += batch_size
                continue

            # Step 4: chunk + embed + index, one paper at a time with retry-on-429.
            page_papers_processed = 0
            page_chunks_indexed = 0
            for paper_dict in to_index:
                stats = await index_paper_with_retry(
                    indexer,
                    opensearch_client,
                    paper_dict,
                    replace_existing=True,
                )
                if stats["errors"] == 0 and stats["chunks_indexed"] > 0:
                    page_papers_processed += 1
                    page_chunks_indexed += stats["chunks_indexed"]
                # Be polite to Jina between papers
                await asyncio.sleep(inter_paper_delay)

            logger.info(
                f"Indexed {page_papers_processed}/{len(to_index)} papers / "
                f"{page_chunks_indexed} chunks this page"
            )
            added += page_papers_processed

        offset += batch_size

    logger.info(
        f"Done. Added {added} paper(s) for category={category} "
        f"(target was {target_count}, scanned offset={offset})."
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--category", required=True, help="arXiv category code, e.g. cs.AI, cs.LG, stat.ML")
    parser.add_argument("--target-count", type=int, default=50, help="Net-new papers to add (default: 50)")
    parser.add_argument("--batch-size", type=int, default=20, help="Papers per arXiv page (default: 20)")
    parser.add_argument(
        "--reprocess",
        action="store_true",
        help="Reprocess (re-download, re-parse, re-index) papers already in the DB.",
    )
    parser.add_argument(
        "--inter-paper-delay",
        type=float,
        default=2.0,
        help="Seconds to sleep between papers during indexing (default: 2.0). "
        "Raise this if you keep hitting Jina 429s.",
    )
    parser.add_argument(
        "--repair-missing-embeddings",
        action="store_true",
        help="Skip arXiv entirely; reindex papers already in Postgres with no chunks in OpenSearch.",
    )
    args = parser.parse_args()

    if args.batch_size < 1 or args.batch_size > 100:
        parser.error("--batch-size must be between 1 and 100")
    if args.target_count < 1:
        parser.error("--target-count must be >= 1")
    if args.inter_paper_delay < 0:
        parser.error("--inter-paper-delay must be >= 0")

    asyncio.run(
        build_corpus(
            category=args.category,
            target_count=args.target_count,
            batch_size=args.batch_size,
            reprocess=args.reprocess,
            inter_paper_delay=args.inter_paper_delay,
            repair_missing_embeddings=args.repair_missing_embeddings,
        )
    )


if __name__ == "__main__":
    main()