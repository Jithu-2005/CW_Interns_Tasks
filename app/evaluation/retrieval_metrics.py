from typing import Any

def context_precision(retrieved_chunk_ids: list[str], expected_chunk_ids: list[str]) -> float | None:
    '''
    Calculate Average Precision for retrieved policy chunks.

    Returns None when the question has no expected relevant chunks.
    '''

    expected = set(expected_chunk_ids)
    if not expected:
        return
    seen = set()
    relevant_count = 0
    precision_sum = 0.0
    for rank, chunk_id in enumerate(retrieved_chunk_ids, start=1):
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        if chunk_id in expected:
            relevant_count += 1
            precision_sum += relevant_count / rank
    return precision_sum / len(expected)

def context_recall(retrieved_chunk_ids: list[str], expected_chunk_ids: list[str]) -> float | None:
    '''
    Calculate the proportion of expected relevant chunks retrieved.

    Returns None when the question has no expected relevant chunks.
    '''

    expected = set(expected_chunk_ids)
    if not expected:
        return
    retrieved = set(retrieved_chunk_ids)
    relevant_retrieved = expected.intersection(retrieved)
    return len(relevant_retrieved) / len(expected)

def evaluate_retrieval(record: dict[str, Any], retrieved_chunk_ids: list[str]) -> dict[str, Any]:
    '''
    Evaluate Context Precision and Context Recall for one question.
    '''

    expected_chunk_ids = record.get('expected_chunk_ids', [])
    precision = context_precision(retrieved_chunk_ids, expected_chunk_ids)
    recall = context_recall(retrieved_chunk_ids, expected_chunk_ids)
    return {'record_id': record['id'], 'context_precision': precision, 'context_recall': recall}

def aggregate_retrieval_scores(results: list[dict[str, Any]]) -> dict[str, float | int | None]:
    '''
    Calculate mean Context Precision and Context Recall.

    Questions without expected chunks are excluded.
    '''

    precision_scores = [result['context_precision'] for result in results if result['context_precision'] is not None]
    recall_scores = [result['context_recall'] for result in results if result['context_recall'] is not None]
    if recall_scores:
        return {'evaluated_questions': len(precision_scores), 'context_precision': sum(precision_scores) / len(precision_scores) if precision_scores else None, 'context_recall': sum(recall_scores) / len(recall_scores)}
    return {'evaluated_questions': None, 'context_precision': None, 'context_recall': None}

# WARNING: Decompyle incomplete
