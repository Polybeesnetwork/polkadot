"""OpenAI-compatible remote embeddings for lightweight serverless deployments."""
import json
import math
from urllib import error, request


class RemoteEmbeddings:
    def __init__(self, base: str, model: str, api_key: str = ''):
        self.base = base.rstrip('/')
        self.model = model
        self.api_key = api_key

    def similarity(self, first: str, second: str) -> float:
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = 'Bearer ' + self.api_key
        payload = json.dumps({'model': self.model, 'input': [first, second]}).encode('utf-8')
        req = request.Request(self.base + '/embeddings', data=payload, headers=headers, method='POST')
        try:
            with request.urlopen(req, timeout=35) as response:
                data = json.load(response)['data']
            if len(data) != 2 or {item['index'] for item in data} != {0, 1}:
                raise ValueError('invalid embedding count or indices')
            vectors = [item['embedding'] for item in sorted(data, key=lambda x: x['index'])]
            a, b = vectors
            if not a or len(a) != len(b) or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in a + b):
                raise ValueError('invalid embedding vectors')
            norm_a = math.sqrt(sum(x*x for x in a))
            norm_b = math.sqrt(sum(x*x for x in b))
            if not norm_a or not norm_b:
                raise ValueError('zero embedding vector')
            return max(-1.0, min(1.0, sum(x*y for x, y in zip(a, b)) / (norm_a * norm_b)))
        except (error.URLError, KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
            raise RuntimeError('The similarity service could not validate the rewrite.') from exc
