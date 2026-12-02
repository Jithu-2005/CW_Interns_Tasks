import json
from pathlib import Path
from typing import Any
from app.rag.chunker import Chunk, load_policy_chunks
DATASET_PATH = Path('data/evaluation/hr_policy_golden_dataset_v1.json')
POLICIES_DIR = Path('data/policies')

class GoldenDataset:
    def __init__(self, dataset_path: Path=DATASET_PATH, policies_dir: Path=POLICIES_DIR):
        self.dataset_path = dataset_path
        self.policies_dir = policies_dir
        self.records = []
        self.chunks = []
        self.chunk_map = {}

    def load(self) -> list[dict[str, Any]]:
        if not self.dataset_path.exists():
            raise FileNotFoundError(f'Golden dataset not found: {self.dataset_path}')
        with self.dataset_path.open('r', encoding='utf-8') as file:
            data = json.load(file)
        self.records = data.get('records', [])
        if not self.records:
            raise ValueError('Golden dataset contains no records.')
        self._validate_records()
        self.chunks = load_policy_chunks(self.policies_dir)
        self.chunk_map = {chunk.chunk_id: chunk for chunk in self.chunks}
        self._validate_chunk_references()
        return self.records

    def _validate_records(self) -> None:
        required_fields = {'id', 'question', 'expected_answer', 'expected_chunk_ids', 'expected_citations', 'expected_answerable'}
        seen_ids = set()
        for record in self.records:
            missing = required_fields - record.keys()
            if missing:
                raise ValueError(f'Record {record.get('id')} is missing: {missing}')
            record_id = record['id']
            if record_id in seen_ids:
                raise ValueError(f'Duplicate record ID: {record_id}')
            seen_ids.add(record_id)

    def _validate_chunk_references(self) -> None:
        for record in self.records:
            for chunk_id in record['expected_chunk_ids']:
                if not chunk_id not in self.chunk_map:
                    continue
                raise ValueError(f'{record['id']}: Unknown chunk ID {chunk_id}')

    def get_chunk(self, chunk_id: str) -> Chunk:
        return self.chunk_map[chunk_id]

    def get_records(self) -> list[dict[str, Any]]:
        return self.records


