"""Local Flask application for the approved IMDb serving contract."""

import os
from time import perf_counter
from uuid import uuid4

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge, UnsupportedMediaType

from flask_app.serving import InvalidReview, ServingError, load_serving_bundle, predict_review
from review_text.resources import ResourceError


MAX_BODY_BYTES = 64 * 1024
MAX_REVIEW_CHARS = 10_000


def _review_input():
    if request.content_length is not None and request.content_length > MAX_BODY_BYTES:
        raise RequestEntityTooLarge()
    if request.is_json:
        try:
            body = request.get_json()
        except (BadRequest, RecursionError):
            raise InvalidReview("invalid_json") from None
        if not isinstance(body, dict):
            raise InvalidReview("invalid_body")
        if "review" not in body:
            raise InvalidReview("missing_review")
        text = body["review"]
    elif request.mimetype in {"application/x-www-form-urlencoded", "multipart/form-data"}:
        fields = request.form.getlist("text")
        if not fields:
            raise InvalidReview("missing_review")
        if len(fields) != 1 or request.files:
            raise InvalidReview("invalid_body")
        text = fields[0]
    else:
        raise UnsupportedMediaType()

    if not isinstance(text, str):
        raise InvalidReview("invalid_review_type")
    if len(text) > MAX_REVIEW_CHARS:
        raise RequestEntityTooLarge()
    if not text.strip():
        raise InvalidReview("empty_review")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise InvalidReview("invalid_review") from None
    return text


def create_app(settings=None):
    """Initialize once per worker. An explicit mapping replaces environment settings."""
    app = Flask(__name__)
    app.config.update(DEBUG=False, MAX_CONTENT_LENGTH=MAX_BODY_BYTES, MAX_FORM_PARTS=4)
    active = None
    release = "-"
    try:
        loaded = load_serving_bundle(os.environ if settings is None else settings)
        release = loaded.metadata.manifest["release_id"]
        active = loaded
        app.logger.info("serving_ready release=%s", release)
    except ServingError as exc:
        app.logger.error("serving_unavailable category=%s", exc)
    except Exception:
        app.logger.error("serving_unavailable category=initialization_failed")

    @app.after_request
    def prevent_stale_responses(response):
        if request.endpoint in {"predict", "ready", "live"}:
            response.cache_control.no_store = True
        return response

    @app.get("/")
    def home():
        return render_template("index.html", result=None)

    @app.get("/health/live")
    def live():
        return jsonify(status="alive")

    @app.get("/health/ready")
    def ready():
        if active is None:
            return jsonify(status="not_ready"), 503
        return jsonify(status="ready")

    @app.post("/predict")
    def predict():
        nonlocal active
        started = perf_counter()
        request_id = uuid4().hex

        def finish(response, status=200, category="ok"):
            response = app.make_response((response, status))
            response.headers["X-Request-ID"] = request_id
            log = app.logger.error if status >= 500 else app.logger.info
            log("prediction request_id=%s status=%d duration_ms=%.2f release=%s category=%s",
                request_id, status, (perf_counter() - started) * 1000, release, category)
            return response

        def error(code, status):
            return finish(jsonify(error={"code": code}), status, code)

        try:
            review = _review_input()
        except InvalidReview as exc:
            return error(str(exc), 400)
        except RequestEntityTooLarge:
            return error("request_too_large", 413)
        except UnsupportedMediaType:
            return error("unsupported_media_type", 415)
        except (BadRequest, ValueError, OSError):
            return error("invalid_body", 400)

        bundle = active
        if bundle is None:
            return error("model_not_ready", 503)
        try:
            result = predict_review(bundle, review)
        except InvalidReview as exc:
            return error(str(exc), 400)
        except ResourceError:
            active = None
            return error("resources_unavailable", 503)
        except Exception:
            # Do not log input, exception text or tracebacks containing user text.
            active = None
            return error("inference_failed", 500)

        if request.is_json:
            return finish(jsonify(result))
        return finish(render_template("index.html", result=result["label"]))

    return app


app = create_app()


if __name__ == "__main__":
    from werkzeug.serving import WSGIRequestHandler

    class PrivateRequestHandler(WSGIRequestHandler):
        def log_request(self, code="-", size="-"):
            # Application logs already record status. Omit URLs and query strings.
            pass

    app.run(host="127.0.0.1", debug=False, use_reloader=False,
            request_handler=PrivateRequestHandler)
