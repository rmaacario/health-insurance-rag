FROM python:3.12-slim

WORKDIR /srv
ENV HF_HOME=/srv/models NLTK_DATA=/srv/nltk_data

COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

RUN python -m nltk.downloader -d /srv/nltk_data punkt_tab \
    && python -c "from sentence_transformers import CrossEncoder, SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/nli-deberta-v3-xsmall'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2')"

COPY app app
COPY examples examples

RUN useradd --create-home assistant && mkdir data && chown assistant data
USER assistant
ENV HF_HUB_OFFLINE=1

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
