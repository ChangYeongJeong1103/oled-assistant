import os
import sys
from pathlib import Path

# Tests never upload traces, even when the local .env turns LangSmith on.
# `load_dotenv()` does not override variables that are already set.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
