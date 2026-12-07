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
