"""SurgiAlert agent (Phase 7)."""
import os

# LangGraph ships with an online tracing client. It is switched off here so that
# patient data never leaves this computer.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"