# Linux amd64, Python 3.11.9. Supply the isolated wp10inputs BuildKit context.
FROM python:3.11.9-slim-bookworm@sha256:8fb099199b9f2d70342674bd9dbccd3ed03a258f26bbd1d556822c6dfc60c317

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# Wheels are build mounts. Neither the cache nor its archives enter image layers.
RUN --network=none \
    --mount=type=bind,from=wp10inputs,source=/wheels,target=/wheels \
    --mount=type=bind,source=flask_app/requirements-linux.lock,target=/runtime.lock \
    python -m pip install --no-index --no-cache-dir --no-compile --only-binary=:all: \
        --require-hashes --find-links=/wheels -r /runtime.lock && \
    python -m pip check

COPY --from=wp10inputs --chmod=0444 /corpora/stopwords.zip /corpora/wordnet.zip /opt/nltk_data/corpora/
COPY --chmod=0444 review_text/__init__.py review_text/adapters.py review_text/normalization.py review_text/resources.py review_text/version.py ./review_text/
COPY --chmod=0444 model_contract.py model_manifest.py pipeline_contract.py sparse_features.py ./
COPY --chmod=0444 flask_app/app.py flask_app/serving.py flask_app/wsgi.py ./flask_app/
COPY --chmod=0444 flask_app/templates/index.html ./flask_app/templates/
COPY --chmod=0444 flask_app/static/analyzer.css flask_app/static/analyzer.js flask_app/static/film.svg flask_app/static/cinema.svg ./flask_app/static/

# COPY permissions also apply to newly created destination directories.
RUN --network=none chmod 0555 /app /app/review_text /app/flask_app /app/flask_app/templates /app/flask_app/static /opt/nltk_data /opt/nltk_data/corpora
USER 10001:10001
RUN --network=none NLTK_DATA=/opt/nltk_data python -c "import waitress, flask_app.serving; from review_text.resources import get_resources; get_resources()"

STOPSIGNAL SIGTERM
HEALTHCHECK --interval=5s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-B", "-m", "flask_app.wsgi", "--healthcheck"]
ENTRYPOINT ["python", "-B", "-m", "flask_app.wsgi"]
