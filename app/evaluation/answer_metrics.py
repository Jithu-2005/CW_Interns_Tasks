import json
from app.llm.base import LLMClient, LLMError
ANSWER_EVALUATION_PROMPT = '\nYou are an evaluator for an HR policy question-answering system.\n\nEvaluate the generated answer using the question, retrieved context,\nand expected reference answer.\n\nReturn only a JSON object with these fields:\n{\n    "faithfulness": 0.0,\n    "answer_relevancy": 0.0,\n    "answer_correctness": 0.0,\n    "reason": "Brief explanation"\n}\n\nScoring rules:\n- Each score must be between 0.0 and 1.0.\n- Faithfulness: How well is the answer supported by the retrieved context?\n- Answer relevancy: How directly does the answer address the question?\n- Answer correctness: How accurately does it match the expected answer?\n- Do not reward unsupported claims.\n- Accept equivalent wording and meaning.\n- Do not require exact wording.\n'

def evaluate_answer(llm: LLMClient, question: str, generated_answer: str, retrieved_context: str, expected_answer: str) -> dict:
    '''Evaluate one generated answer using an LLM judge.'''

    user_prompt = f'\nQuestion:\n{question}\n\nRetrieved context:\n{retrieved_context}\n\nGenerated answer:\n{generated_answer}\n\nExpected reference answer:\n{expected_answer}\n\nEvaluate the generated answer and return the requested JSON.\n'
    try:
        result = llm.complete_json(ANSWER_EVALUATION_PROMPT, user_prompt)
    except LLMError:
        raise
    metrics = {}
    for metric in ('faithfulness', 'answer_relevancy', 'answer_correctness'):
        try:
            score = float(result[metric])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f'Invalid or missing evaluation score: {metric}')
        if not 0.0 <= score <= 1.0:
            raise ValueError(f'{metric} must be between 0.0 and 1.0')
        metrics[metric] = score
    metrics['reason'] = str(result.get('reason', ''))
    return metrics

def abstention_accuracy(expected_answerable: bool, generated_answerable: bool) -> float:
    '''Check whether the system made the correct answer/abstain decision.'''

    return float(expected_answerable == generated_answerable)

def evaluate_abstention(record, policy_answer):
    score = abstention_accuracy(expected_answerable=record['expected_answerable'], generated_answerable=policy_answer.answerable)
    return {'record_id': record['id'], 'abstention_accuracy': score}

