import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from language.workflow import contracts, followup_corpus, followup_investigation, followup_protocol as protocol, prompts
from language.workflow.client import Client
from language.workflow.state import Timeline, write


class FollowupPlanTests(unittest.TestCase):
    def test_resume_old_plan_and_recover_ten_citations(self):
        ids = [f'sample-{i}' for i in range(10)]
        schema = protocol.plan_schema(['C1'], ids)
        old_schema = protocol.plan_schema(['C1'], ids, evidence_limit=8)
        question = dict(question='Which explanation fits?', criticism_ids=['C1'], action='review',
                        hypothesis='A', rival='B', prediction_if_hypothesis='positive',
                        prediction_if_rival='negative', distinguishing_observation='sign', why_new='context')
        short = {**question, 'evidence_ids': ids[:1]}
        original = dict(decision='continue', reason='test', investigations=[short])
        second = {**original, 'investigations': [short, short, {**question, 'evidence_ids': ids}]}
        prompt = prompts.FOLLOWUP_PLAN
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            client = Client({}, root / 'api', root / 'slots')
            with patch.object(client, '_stream', return_value=json.dumps(original)):
                client.request('round-1/plan', prompt, {'round': 1}, old_schema, 1)

            attempt = client.root / 'round-2/plan/attempt-002'
            write(attempt / 'request.json', {'messages': [
                {'role': 'system', 'content': prompt + prompts.SCHEMA_HEADER + json.dumps(old_schema)},
                {'role': 'user', 'content': json.dumps({'round': 2})}]})
            write(attempt / 'completion.json', {'finish_reason': 'stop'})
            (attempt / 'output.txt').write_text(json.dumps(second))

            with patch.object(client, '_stream', side_effect=AssertionError('Unexpected API call')):
                for number, expected in ((1, original), (2, second)):
                    actual = client.request(f'round-{number}/plan', prompt, {'round': number}, schema, 1,
                                            check=lambda p: protocol.check_plan(p, ids), previous_schema=lambda: old_schema)
                    self.assertEqual(actual, expected)
                with self.assertRaisesRegex(ValueError, 'Inputs changed'):
                    client.request('round-1/plan', prompt, {'round': 2}, schema, 1, previous_schema=lambda: old_schema)

        with self.assertRaisesRegex(ValueError, 'unexpected value'):
            contracts.validate({**original, 'investigations': [{**question, 'evidence_ids': ids + ['unknown']}]}, schema)
        with self.assertRaisesRegex(ValueError, 'unexpected item count 6'):
            contracts.validate({**original, 'investigations': [short] * 6}, schema)

    def test_followup_round_runs_investigations_in_parallel_and_preserves_order(self):
        barrier = threading.Barrier(2, timeout=5)
        order = []

        def make_question(text):
            return dict(question=text, criticism_ids=['C1'], action='review', evidence_ids=['e1'],
                        hypothesis='A', rival='B', prediction_if_hypothesis='pos',
                        prediction_if_rival='neg', distinguishing_observation='sign', why_new='new')

        class FakeClient:
            def request(self, name, prompt, packet, schema, stage, check=None, *, previous_schema=None):
                if name == 'round-1/plan':
                    order.append('round-1-plan')
                    return dict(decision='continue', reason='test',
                                investigations=[make_question('First?'), make_question('Second?')])
                if name == 'round-2/plan':
                    order.append('round-2-plan')
                    return dict(decision='stop', reason='done', investigations=[])
                if name in ('r1-i1/assessment', 'r1-i2/assessment'):
                    barrier.wait()
                    return dict(result=f'done {name}', verdict='survived',
                                suggested_revision='', evidence_ids=['e1'])
                raise AssertionError(f'Unexpected request: {name}')

        class DummyExecutor:
            def validate_spec(self, *args):
                raise AssertionError('review should not validate spec')

            def execute(self, *args):
                raise AssertionError('review should not execute')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = {'initial': {}, 'original_criticism': [{'id': 'C1', 'attack': 'a'}],
                    'catalog': {'e1': {'id': 'e1', 'text': 'Colorado', 'activation': 10.0}}}
            result = followup_investigation.rounds(
                FakeClient(), DummyExecutor(), base, root, {'max_tokens': 128}, Timeline(root))
            self.assertEqual([r['id'] for r in result['rounds'][0]['investigations']], ['r1-i1', 'r1-i2'])
            self.assertEqual(order, ['round-1-plan', 'round-2-plan'])
            self.assertEqual(result['stop_reason'], 'no_new_distinguishable_questions')

    def test_corpus_lookup_accepts_legacy_native_channel_names(self):
        import numpy as np

        vocab = ['Colorado', ' Denver']

        class FakeEncoding:
            def __init__(self, ids, offsets):
                self.ids = ids
                self.offsets = offsets

        class FakeTokenizer:
            def decode(self, ids, skip_special_tokens=False):
                return ''.join(vocab[i] for i in ids)

            def encode(self, text, add_special_tokens=False):
                ids, offsets, pos = [], [], 0
                while pos < len(text):
                    for idx, tok in enumerate(vocab):
                        if text.startswith(tok, pos):
                            ids.append(idx)
                            offsets.append((pos, pos + len(tok)))
                            pos += len(tok)
                            break
                    else:
                        raise ValueError(f'Unknown token at {pos}')
                return FakeEncoding(ids, offsets)

        class FakeBatch:
            def __init__(self, rows):
                self._rows = rows

            def to_pylist(self):
                return self._rows

        class FakeDocuments:
            def __init__(self, rows):
                self._rows = rows

            def to_batches(self, max_chunksize=256):
                yield FakeBatch(self._rows)

        class FakeDataset:
            def __init__(self, channels):
                self.manifest = {'channels': channels, 'documents': 1, 'tokens': 2}
                self.documents = FakeDocuments([{'document_id': 7, 'token_start': 0, 'token_count': 2}])
                self.token_ids = np.array([0, 1], dtype=np.uint32)

            def document_activations(self, doc_id, neuron):
                return {'token_ids': self.token_ids,
                        'activations': np.array([[1.0, 2.0, 2.0], [3.0, 4.0, 12.0]], dtype=np.float32)}

        spec = {'groups': [{'label': 'Denver', 'terms': ['Denver']}]}
        for channels in (['gate', 'value', 'product'], ['gate_raw', 'value_raw', 'native_product']):
            result = followup_corpus._lookup(FakeDataset(channels), FakeTokenizer(), 'L55_N11703', spec)
            self.assertEqual(len(result['rows']), 1)
            self.assertEqual(result['rows'][0]['selected']['product'], 12.0)
        with self.assertRaisesRegex(ValueError, 'native gate, value and product channels'):
            followup_corpus._lookup(FakeDataset(['gate', 'product']), FakeTokenizer(), 'L55_N11703', spec)
