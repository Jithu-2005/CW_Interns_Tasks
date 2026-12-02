from statistics import mean
from app.config import get_settings
from app.bootstrap import build_assistant
from app.observability import observe_chat_turn, flush_langfuse
from app.evaluation.dataset import GoldenDataset
from app.evaluation.retrieval_metrics import evaluate_retrieval
from app.evaluation.answer_metrics import evaluate_answer, evaluate_abstention
from app.evaluation.citation_metrics import evaluate_citations
from app.llm.base import LLMError
METRIC_NAMES = ['context_precision', 'context_recall', 'faithfulness', 'answer_relevancy', 'answer_correctness', 'citation_accuracy', 'abstention_accuracy']

def run_full_evaluation():
    dataset = GoldenDataset()
    records = dataset.load()
    print(f'\nGolden questions: {len(records)}')
    settings = get_settings()
    assistant = build_assistant(settings)
    all_results = []
    for index, record in enumerate(records, start=1):
        question_id = record['id']
        question = record['question']
        print(f'\n[{index}/{len(records)}] Evaluating: {question_id}')
        result = {'record_id': question_id}
        with observe_chat_turn(session_id=f'evaluation-{question_id}', thread_id=question_id) as span:
            policy_answer = assistant.qa.answer(question)
            if policy_answer is None:
                print('PolicyQA returned None. Skipping question.')
                continue
        retrieved_ids = [chunk.chunk_id for chunk in policy_answer.retrieved_chunks]
        retrieval_result = evaluate_retrieval(record, retrieved_ids)
        result.update(retrieval_result)
        citation_result = evaluate_citations(record, policy_answer)
        result.update(citation_result)
        abstention_result = evaluate_abstention(record, policy_answer)
        result.update(abstention_result)
        if record['expected_answerable'] and policy_answer.answerable and policy_answer.retrieved_chunks:
            retrieved_context = '\n\n'.join((chunk.text for chunk in policy_answer.retrieved_chunks))
            try:
                answer_scores = evaluate_answer(llm=assistant.qa.llm, question=question, generated_answer=policy_answer.text, retrieved_context=retrieved_context, expected_answer=record['expected_answer'])
                result.update(answer_scores)
            except (LLMError, ValueError) as exc:
                print(f'Answer evaluation failed: {exc}')
        if span is not None:
            for metric in METRIC_NAMES:
                value = result.get(metric)
                if value is not None:
                    try:
                        span.score_trace(name=metric, value=float(value), data_type='NUMERIC')
                    except Exception as exc:
                        print(f'Langfuse score recording failed for {metric}: {type(exc).__name__}')
                        continue
        all_results.append(result)
        print(f'Context Precision: {result.get('context_precision')} | Context Recall: {result.get('context_recall')} | Abstention: {result.get('abstention_accuracy')}')
        continue
    print('\n========== FINAL EVALUATION RESULTS ==========')
    print(f'Total questions: {len(records)}')
    print(f'Completed questions: {len(all_results)}')
    for metric in METRIC_NAMES:
        values = [result[metric] for result in all_results if result.get(metric) is not None]
        if values:
            average = mean(values)
            print(f'{metric.replace('_', ' ').title()}: {average:.4f} ({average * 100:.2f}%) | Evaluated: {len(values)}')
        else:
            print(f'{metric.replace('_', ' ').title()}: Not evaluated')
    print('==============================================')
    flush_langfuse()
    print('\nLangfuse evaluation run completed.')

if __name__ == '__main__':
    run_full_evaluation()
