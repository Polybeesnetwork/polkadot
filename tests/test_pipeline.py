import numpy as np
import pytest
from app.pipeline import lock_entities, restore, refine, references, validate_numbers

class Model:
    def __init__(self, score=1): self.score = score
    def encode(self, texts, normalize_embeddings=True):
        return np.array([[1., 0.], [self.score, (1-self.score**2)**.5]])

def test_locks_and_restores_citations_numbers_and_terms():
    text = 'Neural network accuracy was 95% (Smith, 2020) [12].'
    locked = lock_entities(text, ['Neural network'])
    assert len(locked.values) == 4
    assert restore(locked.masked, locked) == text
    with pytest.raises(ValueError): restore(locked.masked.replace('⟦LOCK_0000⟧', ''), locked)
    with pytest.raises(ValueError): restore(locked.masked + ' ⟦LOCK_9999⟧', locked)

def test_rejects_new_numbers():
    with pytest.raises(ValueError): validate_numbers('There were 12 cases.', 'There were 12 cases and 5 deaths.')

def test_pass_and_no_unsafe_claims():
    text = 'The neural network showed 95% accuracy (Smith, 2020).'
    result = refine(text, 'general', 'light', ['neural network'], Model(), generator=lambda t, *args: t)
    assert result['refined'] == text and result['similarity'] == 1
    assert result['references'] == []
    assert any('not proof' in x for x in result['warnings'])

def test_retries_and_fails_closed():
    calls = []
    def generator(text, *args):
        calls.append(text)
        return text.replace('⟦LOCK_0000⟧', 'changed')
    with pytest.raises(ValueError, match='three attempts'):
        refine('There were 12 samples in the analysis.', 'general', 'deep', [], Model(), generator=generator)
    assert len(calls) == 3
    with pytest.raises(ValueError, match='three attempts'):
        refine('There were 12 samples in the analysis.', 'general', 'light', [], Model(.89), generator=lambda t,*a:t)
    with pytest.raises(RuntimeError, match='not configured'):
        refine('There were 12 samples in the analysis.', 'general', 'light', [], None)

def test_reference_filter(tmp_path):
    f = tmp_path / 'refs.json'
    f.write_text('[{"discipline":"economics","year":2020,"title":"A","url":"https://example.org","excerpt":"Text","license":"CC BY"},{"discipline":"economics","year":2022,"title":"B","url":"https://example.org","excerpt":"Text","license":"CC BY"}]')
    assert len(references('economics', str(f))) == 1
    assert references('general', str(f)) == []


def test_academic_style_is_passed_to_each_attempt():
    seen = []
    def generator(text, discipline, intensity, refs, feedback, academic_style):
        seen.append((academic_style, feedback))
        return text if len(seen) > 1 else text.replace('⟦LOCK_0000⟧', '')
    result = refine('There were 12 samples in the analysis.', 'general', 'deep', [], Model(),
                    generator=generator, academic_style='academic-formal')
    assert [x[0] for x in seen] == ['academic-formal', 'academic-formal']
    assert seen[1][1]
    assert result['academic_style'] == 'academic-formal'


def test_prompt_calibrates_style_even_with_deep_rewrite(monkeypatch):
    import json
    from app.pipeline import generate
    monkeypatch.setenv('EDITOR_API_BASE', 'https://example.test/v1')
    monkeypatch.setenv('EDITOR_MODEL', 'example-model')
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return b'{"choices":[{"message":{"content":"Edited text"}}]}'
    def fake_urlopen(req, timeout):
        payload = json.loads(req.data)
        prompt = payload['messages'][0]['content']
        assert 'university student assignment' in prompt
        assert 'Do not elevate the text to expert or journal-level prose' in prompt
        assert 'without adding or omitting claims' in prompt
        return Response()
    monkeypatch.setattr('app.pipeline.request.urlopen', fake_urlopen)
    assert generate('Draft text', 'general', 'deep', []) == 'Edited text'


def test_psychology_guidance_reaches_editor(monkeypatch):
    import json
    from app.pipeline import generate
    monkeypatch.setenv('EDITOR_API_BASE', 'https://example.test/v1')
    monkeypatch.setenv('EDITOR_MODEL', 'example-model')
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return b'{"choices":[{"message":{"content":"Edited text"}}]}'
    def fake_urlopen(req, timeout):
        messages = json.loads(req.data)['messages']
        assert 'psychological constructs' in messages[0]['content']
        assert 'Discipline: psychology' in messages[1]['content']
        return Response()
    monkeypatch.setattr('app.pipeline.request.urlopen', fake_urlopen)
    assert generate('A psychology draft', 'psychology', 'light', []) == 'Edited text'


def test_remote_embedding_similarity_and_fail_closed(monkeypatch):
    import json
    from app.embeddings import RemoteEmbeddings
    responses = [
        {'data': [{'index': 1, 'embedding': [1, 0]}, {'index': 0, 'embedding': [1, 0]}]},
        {'data': [{'index': 0, 'embedding': [0, 0]}, {'index': 1, 'embedding': [1, 0]}]},
    ]
    class Response:
        def __init__(self, data): self.data = data
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return json.dumps(self.data).encode()
    def fake_urlopen(req, timeout):
        assert req.full_url == 'https://example.test/v1/embeddings'
        assert json.loads(req.data)['input'] == ['original', 'rewrite']
        return Response(responses.pop(0))
    monkeypatch.setattr('app.embeddings.request.urlopen', fake_urlopen)
    model = RemoteEmbeddings('https://example.test/v1', 'model')
    assert model.similarity('original', 'rewrite') == 1
    with pytest.raises(RuntimeError, match='similarity service'):
        model.similarity('original', 'rewrite')
