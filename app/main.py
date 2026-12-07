import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Literal

from .pipeline import refine
from .embeddings import RemoteEmbeddings

ROOT = Path(__file__).resolve().parent.parent
state = {'model': None, 'nlp': None, 'model_error': None, 'ner_error': None}

@asynccontextmanager
async def lifespan(app: FastAPI):
    embedding_base = os.getenv('EMBEDDING_API_BASE')
    embedding_model = os.getenv('EMBEDDING_MODEL')
    model_name = os.getenv('SIMILARITY_MODEL')
    if embedding_base and embedding_model:
        state['model'] = RemoteEmbeddings(embedding_base, embedding_model, os.getenv('EMBEDDING_API_KEY', ''))
    elif model_name:
        try:
            from sentence_transformers import SentenceTransformer
            state['model'] = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            state['model_error'] = 'Could not load the local similarity model.'
    ner_name = os.getenv('SPACY_MODEL')
    if ner_name:
        try:
            import spacy
            state['nlp'] = spacy.load(ner_name)
        except Exception:
            state['ner_error'] = 'Could not load the configured spaCy model.'
    yield

app = FastAPI(title='Ruang Editorial', lifespan=lifespan)
app.mount('/static', StaticFiles(directory=ROOT / 'static'), name='static')

class RefineRequest(BaseModel):
    text: str = Field(min_length=30, max_length=12000)
    discipline: Literal['general', 'medicine', 'biomedicine', 'psychology', 'psychiatry', 'nursing', 'public-health', 'pharmacy', 'dentistry', 'computer-science', 'economics'] = 'general'
    intensity: Literal['light', 'deep'] = 'light'
    academic_style: Literal['academic-clear', 'academic-formal', 'academic-explanatory'] = 'academic-clear'
    terms: list[str] = Field(default_factory=list, max_length=50)

@app.get('/')
def index():
    return FileResponse(ROOT / 'static/index.html')

def ensure_remote_model():
    # Some serverless ASGI adapters do not run lifespan hooks.
    if state['model'] is None and os.getenv('EMBEDDING_API_BASE') and os.getenv('EMBEDDING_MODEL'):
        state['model'] = RemoteEmbeddings(os.environ['EMBEDDING_API_BASE'], os.environ['EMBEDDING_MODEL'], os.getenv('EMBEDDING_API_KEY', ''))

@app.get('/api/status')
def status():
    ensure_remote_model()
    return {'editor_configured': bool(os.getenv('EDITOR_API_BASE') and os.getenv('EDITOR_MODEL')),
            'similarity_ready': state['model'] is not None, 'ner_ready': state['nlp'] is not None,
            'model_error': state['model_error'], 'ner_error': state['ner_error']}

@app.post('/api/refine')
async def edit(body: RefineRequest):
    if not body.text.strip():
        raise HTTPException(422, 'Please enter a draft.')
    ensure_remote_model()
    try:
        return await run_in_threadpool(refine, body.text, body.discipline, body.intensity, body.terms, state['model'], state['nlp'], academic_style=body.academic_style)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
