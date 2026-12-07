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
