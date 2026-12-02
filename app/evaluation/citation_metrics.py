def citation_accuracy(generated_chunk_ids: list[str], expected_chunk_ids: list[str]) -> float | None:
    '''
    Calculate citation F1 based on generated and expected chunk IDs.
    Returns None when no expected citations exist.
    '''

    expected = set(expected_chunk_ids)
    generated = set(generated_chunk_ids)
    if not expected:
        return
    if not generated:
        return 0.0
    correct = len(generated.intersection(expected))
    precision = correct / len(generated)
    recall = correct / len(expected)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)

def evaluate_citations(record, policy_answer):
    generated_ids = [chunk.chunk_id for chunk in policy_answer.sources]
    score = citation_accuracy(generated_chunk_ids=generated_ids, expected_chunk_ids=record['expected_chunk_ids'])
    return {'record_id': record['id'], 'citation_accuracy': score}

