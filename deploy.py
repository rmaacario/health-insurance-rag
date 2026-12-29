"""Put the demo online: modal deploy deploy.py"""
import modal

MODELS = (
    "from sentence_transformers import CrossEncoder, SentenceTransformer; "
    "SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); "
    "CrossEncoder('cross-encoder/nli-deberta-v3-xsmall'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2')"
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install_from_requirements("requirements.txt")
    .env({
        "HF_HOME": "/srv/models",
        "NLTK_DATA": "/srv/nltk_data",
        "VECTOR_STORE_PATH": "/srv/index",
        "LOG_PATH": "/tmp/answers.jsonl",
        "LLM_MODEL": "gemini-3.5-flash-lite",
        "DEMO": "true",
        "QUESTIONS_PER_DAY": "150",
        "MAX_PAGES": "200",
    })
    .run_commands("python -m nltk.downloader -d /srv/nltk_data punkt_tab", f'python -c "{MODELS}"')
    .workdir("/srv")
    .add_local_dir("app", "/srv/app", copy=True, ignore=["**/__pycache__"])
    .add_local_dir("examples", "/srv/examples", copy=True, ignore=["**/__pycache__"])
    .run_commands("python -m app.prepare examples")
    .env({"HF_HUB_OFFLINE": "1"})
)

app = modal.App("health-insurance-assistant", image=image)


@app.function(
    secrets=[modal.Secret.from_name("gemini")],
    cpu=1,
    memory=2048,
    max_containers=1,  # one copy, so the limits kept in memory hold and the cost stays low
    scaledown_window=300,
)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    from app.main import app as service

    return service
