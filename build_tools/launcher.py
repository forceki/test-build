"""Desktop entry point: runs the Gradio app locally (no Colab cells, no public share link)."""
import multiprocessing
import os
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    base = os.path.dirname(sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__))
    os.chdir(base)                      # nil_cache/ is created next to the program
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    import nil_app

    print("Starting NIL tool; the browser opens automatically. Close this window to stop.", flush=True)
    nil_app.launch(nil_app.build_ui(None), share=False, inbrowser=True, server_name="127.0.0.1")
