"""Run query-aware evidence and answer synthesis."""

from __future__ import annotations

from dataclasses import replace
import logging
from pathlib import Path
from typing import Callable, TypeVar

from mosaicrag.answering import (
    backcheck_candidates,
    build_document_candidates,
    build_final_judge_candidates,
    generate_claim_answers,
    generate_final_answer,
    resolve_doc_triple_answer_jobs,
    submit_doc_triple_answer_jobs,
)
from mosaicrag.artifacts import append_artifact, finalize_outputs, initialize_outputs
from mosaicrag.cache import TripleCacheStore
from mosaicrag.claim import build_claims
from mosaicrag.config import PipelineConfig, config_to_dict
from mosaicrag.data import load_dataset_examples
from mosaicrag.extract import extract_doc_triples_for_example
from mosaicrag.preprocess import build_spacy_pipeline
from mosaicrag.query import analyse_query
from mosaicrag.recall import recall_triple_ids
from mosaicrag.records import (
    DocTripleRecord,
    PipelineArtifacts,
    PipelineExampleRecord,
    PredictionRecord,
    SectionTripleRecord,
)
from mosaicrag.runtime import RuntimeResources, build_runtime, set_seed

logger = logging.getLogger(__name__)
Triple = TypeVar("Triple", SectionTripleRecord, DocTripleRecord)


def _validate_cache_coverage(examples: list[PipelineExampleRecord], cache: TripleCacheStore) -> None:
    errors: list[str] = []
    for example in examples:
        context_ids = {context.id for context in example.contexts}
        for label, lookup in (("section", cache.get_section), ("document", cache.get_doc)):
            records = lookup(example.query)
            if records is None:
                errors.append(f"{example.example_id}: missing {label} triples")
            elif any(record.context_id not in context_ids for record in records):
                errors.append(f"{example.example_id}: {label} triple context ID mismatch")
    if errors:
        details = " | ".join(errors[:10])
        raise ValueError(
            f"Read-only cache validation failed in {cache.section_cache_path.parent} "
            f"({len(errors)} issues): {details}"
        )


def _get_triples(
    example: PipelineExampleRecord,
    *,
    read: Callable[[str], list[Triple] | None],
    write: Callable[[str, list[Triple]], None],
    extract: Callable[[], list[Triple]],
    read_only: bool,
    label: str,
) -> list[Triple]:
    if not example.contexts:
        if not read_only:
            write(example.query, [])
        return []
    records = read(example.query)
    if records is not None:
        return records
    if read_only:
        raise ValueError(f"{label} triples are missing for {example.example_id}.")
    records = extract()
    write(example.query, records)
    return records


def run_one_example(example: PipelineExampleRecord, runtime: RuntimeResources) -> PipelineArtifacts:
    query = example.query
    contexts = example.contexts
    cache = runtime.cache
    analysis = analyse_query(query, query_analyser_llm=runtime.query_analyser)
    query_target = analysis.query_target

    section_triples = _get_triples(
        example, read=cache.get_section, write=cache.save_section,
        extract=lambda: runtime.extract_sections(contexts), read_only=cache.read_only, label="Section",
    )
    doc_triples = _get_triples(
        example,
        read=cache.get_doc,
        write=cache.save_doc,
        extract=lambda: extract_doc_triples_for_example(
            query=query, query_analysis=analysis, contexts=contexts, document_extractor_llm=runtime.query_analyser,
        ),
        read_only=cache.read_only,
        label="Document",
    )

    doc_answer_jobs = submit_doc_triple_answer_jobs(
        query=query,
        query_target=query_target,
        doc_triples=doc_triples,
        answer_generator_llm=runtime.answer_generator,
        executor=runtime.executor,
    )
    recall = runtime.config.recall
    recalled_ids = recall_triple_ids(
        analysis,
        section_triples,
        runtime.embedder,
        query=query,
        entity_recall_p=recall.entity_recall_p,
        relation_recall_p=recall.relation_recall_p,
        recall_temperature=recall.recall_temperature,
    )
    if not recalled_ids:
        recalled_ids = [triple.triple_id for triple in section_triples]
    triples_by_id = {triple.triple_id: triple for triple in section_triples}
    claims = build_claims([triples_by_id[triple_id] for triple_id in recalled_ids])
    claim_answers = generate_claim_answers(
        query=query,
        query_target=query_target,
        claims=claims,
        contexts=contexts,
        answer_generator_llm=runtime.answer_generator,
        executor=runtime.executor,
    )
    doc_answers = resolve_doc_triple_answer_jobs(doc_answer_jobs)

    candidates = build_document_candidates(
        claim_answers=claim_answers, doc_triple_answers=doc_answers, contexts=contexts,
    )
    backchecks = backcheck_candidates(
        query=query,
        query_target=query_target,
        document_candidates=candidates,
        contexts=contexts,
        backchecker_llm=runtime.backchecker,
        executor=runtime.executor,
    )
    final_candidates = build_final_judge_candidates(
        document_candidates=candidates, candidate_backchecks=backchecks,
    )
    final = generate_final_answer(
        query=query,
        query_target=query_target,
        contexts=contexts,
        final_judge_candidates=final_candidates,
        judger_llm=runtime.judger,
    )
    return PipelineArtifacts(
        example=example,
        query_analysis=analysis,
        section_triples=section_triples,
        doc_triples=doc_triples,
        recalled_section_triple_ids=recalled_ids,
        claims=claims,
        claim_answers=claim_answers,
        doc_triple_answers=doc_answers,
        document_candidates=candidates,
        candidate_backchecks=backchecks,
        final_judge_candidates=final_candidates,
        final_judge_reasoning=final.reasoning,
        final_raw_output=final.raw_output,
        final_judge_answer=final.answer,
        prediction=PredictionRecord(
            example_id=example.example_id,
            dataset_name=example.dataset_name,
            query=query,
            prediction=final.answer,
        ),
    )


def run_pipeline(config: PipelineConfig) -> list[PipelineArtifacts]:
    # Use the same API settings for cache selection and both model clients.
    config = replace(config, api_backend=replace(config.api_backend))
    logging.basicConfig(level=getattr(logging, config.log_level.upper(), logging.INFO))
    set_seed(config.seed)
    nlp = build_spacy_pipeline(config.spacy_model)
    examples = load_dataset_examples(
        dataset_name=config.dataset_name,
        data_path=config.data_path,
        case_num=config.case_num,
        top_k=config.top_k,
        dataset_split=config.dataset_split,
        nlp=nlp,
        max_sent_len=config.max_sent_len,
    )
    cache = TripleCacheStore(
        dataset_name=config.dataset_name,
        model_name=config.api_backend.model_name,
        base_url=config.api_backend.base_url,
        cache_root=config.cache_dir,
        read_only=config.cache_read_only,
    )
    if cache.read_only:
        _validate_cache_coverage(examples, cache)

    runtime = build_runtime(config, cache)
    output_dir = Path(config.output_dir)
    payload = config_to_dict(config)
    completed: list[PipelineArtifacts] = []
    outputs_initialized = False
    try:
        initialize_outputs(output_dir, payload)
        outputs_initialized = True
        for example in examples:
            logger.info("Processing %s", example.example_id)
            runtime.api_backend.reset_request_memoization()
            artifact = run_one_example(example, runtime)
            append_artifact(output_dir, artifact)
            completed.append(artifact)
    finally:
        try:
            runtime.close()
        finally:
            if outputs_initialized:
                finalize_outputs(output_dir, payload)
    logger.info("Saved %d completed samples to %s", len(completed), output_dir)
    return completed
