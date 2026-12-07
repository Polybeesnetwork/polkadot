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
