"""Limits and paths of the agent."""
import os
from pathlib import Path

RUNS_DIR = Path("data/agent/runs")  # ignored by git: contains patient data
MAX_GRAPH_STEPS = 15  # LangGraph stops a run that goes beyond this
MAX_TOOL_ATTEMPTS = 2
# After this many seconds the language model is no longer called.
TIME_LIMIT_S = float(os.getenv("SURGIALERT_AGENT_TIME_LIMIT", "600"))
MAX_SUMMARY_WORDS = 120