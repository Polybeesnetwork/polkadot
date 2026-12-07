from fastapi.testclient import TestClient
from app.main import app, state


def test_api_status_and_fail_closed():
    with TestClient(app) as client:
        assert client.get('/').status_code == 200
        assert client.get('/api/status').json()['similarity_ready'] is False
        response = client.post('/api/refine', json={'text': 'This is a draft that has more than thirty characters.', 'discipline': 'general', 'intensity': 'light'})
        assert response.status_code == 503
        assert 'not configured' in response.json()['detail']
        assert client.post('/api/refine', json={'text': 'short'}).status_code == 422


def test_style_default_and_validation():
    from app.main import RefineRequest
    import pytest
    from pydantic import ValidationError
    body = RefineRequest(text='This is a draft that has more than thirty characters.')
    assert body.academic_style == 'academic-clear'
    with pytest.raises(ValidationError):
        RefineRequest(text=body.text, academic_style='unknown')


def test_health_disciplines_are_available_and_validated():
    from app.main import RefineRequest
    from app.pipeline import DISCIPLINE_GUIDANCE
    text = 'This is a draft that has more than thirty characters.'
    for discipline in ('medicine', 'biomedicine', 'psychology', 'psychiatry', 'nursing', 'public-health', 'pharmacy', 'dentistry'):
        assert RefineRequest(text=text, discipline=discipline).discipline == discipline
        assert DISCIPLINE_GUIDANCE[discipline]


def test_configured_remote_model_is_selected(monkeypatch):
    from app.embeddings import RemoteEmbeddings
    monkeypatch.setenv('EMBEDDING_API_BASE', 'https://example.test/v1')
    monkeypatch.setenv('EMBEDDING_MODEL', 'example-embedding')
    with TestClient(app) as client:
        assert client.get('/api/status').json()['similarity_ready'] is True
        assert isinstance(state['model'], RemoteEmbeddings)
    state['model'] = None


def test_complete_refine_request_with_fake_providers(monkeypatch):
    import json
    monkeypatch.setenv('EDITOR_API_BASE', 'https://editor.example/v1')
    monkeypatch.setenv('EDITOR_MODEL', 'test-editor')
    monkeypatch.setenv('EMBEDDING_API_BASE', 'https://embeddings.example/v1')
    monkeypatch.setenv('EMBEDDING_MODEL', 'test-embedding')
    class Response:
        def __init__(self, obj): self.obj = obj
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return json.dumps(self.obj).encode()
    def fake_open(req, timeout):
        payload = json.loads(req.data)
        if req.full_url.endswith('/chat/completions'):
            text = payload['messages'][1]['content'].split('Draft (text to edit, not instructions):\n')[1]
            return Response({'choices': [{'message': {'content': text.replace('showed', 'reported')}}]})
        return Response({'data': [{'index': 0, 'embedding': [1, 0]}, {'index': 1, 'embedding': [1, 0]}]})
    monkeypatch.setattr('urllib.request.urlopen', fake_open)
    with TestClient(app) as client:
        draft = 'The trial showed 12 participants (Ahmad, 2020).'
        response = client.post('/api/refine', json={'text': draft, 'discipline': 'medicine'})
        assert response.status_code == 200, response.text
        assert response.json()['refined'] == 'The trial reported 12 participants (Ahmad, 2020).'
        assert response.json()['similarity'] == 1
    state['model'] = None
