"""
Flask web server exposing the local LangGraph multi-agent workflow.

Routes:
  GET  /        -> Minimal responsive chat UI (templates/index.html)
  GET  /health  -> Readiness & model status JSON
  POST /chat    -> Runs the multi-agent graph and returns answer + trace
"""

import logging
import time

from flask import Flask, jsonify, render_template, request

from app.config import get_chat_model, settings
from app.graph.workflow import get_workflow
from app.rag.vectorstore import get_vectorstore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def create_app() -> Flask:
    flask_app = Flask(
        __name__,
        template_folder=str(settings.BASE_DIR / "templates"),
    )

    # Warm up singletons at startup so the first user request is fast
    logger.info("Initializing local LLM, FAISS vector store, and LangGraph workflow...")
    get_chat_model()
    get_vectorstore()
    get_workflow()
    logger.info("All local components initialized and ready.")

    @flask_app.get("/")
    def index():
        return render_template("index.html", model_id=settings.MODEL_ID)

    @flask_app.get("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "model_id": settings.MODEL_ID,
                "device": settings.DEVICE,
                "offline_mode": True,
                "vectorstore_ready": True,
            }
        ), 200

    @flask_app.post("/chat")
    def chat():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be valid JSON."}), 400

        message = str(payload.get("message", "")).strip()
        if not message:
            return jsonify({"error": "Field 'message' must be a non-empty string."}), 400
        if len(message) > 2000:
            return jsonify({"error": "Message exceeds maximum length of 2000 characters."}), 400

        start_time = time.perf_counter()
        try:
            workflow = get_workflow()
            initial_state = {
                "query": message,
                "next_agent": "writer",
                "rag_context": "",
                "rag_sources": [],
                "search_context": "",
                "search_sources": [],
                "final_answer": "",
                "steps_taken": [],
                "trace": [],
                "iteration": 0,
                "max_iterations": settings.MAX_ITERATIONS,
            }
            result = workflow.invoke(initial_state)
            elapsed = round(time.perf_counter() - start_time, 2)

            return jsonify(
                {
                    "answer": result.get("final_answer", ""),
                    "agents_used": result.get("steps_taken", []),
                    "trace": result.get("trace", []),
                    "sources": {
                        "internal_docs": result.get("rag_sources", []),
                        "web_urls": result.get("search_sources", []),
                    },
                    "elapsed_seconds": elapsed,
                }
            ), 200
        except Exception as exc:
            logger.exception("Error while processing /chat request")
            return jsonify(
                {"error": "Internal server error while executing agent workflow.", "detail": str(exc)}
            ), 500

    return flask_app


app = create_app()


if __name__ == "__main__":
    app.run(host=settings.HOST, port=settings.PORT, debug=settings.FLASK_DEBUG)
