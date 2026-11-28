"""All settings of the retrieval system (Phase 6)."""
import os
from pathlib import Path

SOURCES_CSV = Path("rag/sources.csv")  # committed: which documents are used
SOURCES_REPORT = Path("docs/rag_sources.md")  # committed: citation list
DOCUMENTS_DIR = Path("data/rag/documents")  # ignored by git: downloaded text
INDEX_DIR = Path("data/rag/index")  # ignored by git: vectors
QUESTIONS_FILE = Path("rag/eval_questions.json")
EVAL_REPORT = Path("docs/rag_evaluation.md")

EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
ALLOWED_LICENSES = ("cc by", "cc0")
MIN_YEAR = 2015
CANDIDATES_PER_TOPIC = 10

OLLAMA_URL = os.getenv("SURGIALERT_OLLAMA_URL", "http://127.0.0.1:11434")
EMBED_MODEL = os.getenv("SURGIALERT_EMBED_MODEL", "nomic-embed-text")
LLM_MODEL = os.getenv("SURGIALERT_LLM_MODEL", "llama3.2:3b")

CHUNK_WORDS = 220
CHUNK_OVERLAP = 40
TOP_K = 4
MAX_CHUNKS_PER_DOCUMENT = 2
# Passages scoring below this are treated as "no evidence". 0.55 is only a
# starting value: replace it with the one recommended by `python -m rag.cli eval`.
MIN_SCORE = float(os.getenv("SURGIALERT_MIN_SCORE", "0.658"))

_AFTER_SURGERY = "(TITLE:postoperative OR TITLE:perioperative OR TITLE:surgery)"
_ABOUT_SURGERY = "(ABSTRACT:postoperative OR ABSTRACT:perioperative)"
TOPIC_QUERIES = {
    "kidney": f'TITLE:"acute kidney injury" AND {_AFTER_SURGERY}',
    "blood": "(TITLE:anemia OR TITLE:anaemia OR TITLE:bleeding OR TITLE:transfusion) "
             "AND (TITLE:postoperative OR TITLE:perioperative)",
    "coagulation": f"(TITLE:thrombocytopenia OR TITLE:coagulopathy) AND {_AFTER_SURGERY}",
    "electrolytes": "(TITLE:hyponatremia OR TITLE:hyponatraemia OR TITLE:hyperkalemia OR "
                    "TITLE:hypokalemia OR TITLE:hypocalcemia OR TITLE:electrolyte) "
                    f"AND {_ABOUT_SURGERY}",
    "liver": "(TITLE:liver OR TITLE:hepatic OR TITLE:hyperbilirubinemia OR TITLE:jaundice) "
             "AND (TITLE:dysfunction OR TITLE:failure OR TITLE:jaundice OR "
             f"TITLE:hyperbilirubinemia) AND {_ABOUT_SURGERY}",
    "glucose": "(TITLE:hyperglycemia OR TITLE:hyperglycaemia OR TITLE:glycemic OR "
               f"TITLE:glucose) AND {_AFTER_SURGERY}",
    "monitoring": '(TITLE:"early warning" OR TITLE:deterioration OR TITLE:monitoring) '
                  "AND TITLE:postoperative",
}
TOPIC_QUERIES.update({'coagulation': '(TITLE:thrombocytopenia OR TITLE:coagulopathy OR TITLE:coagulation OR TITLE:platelet OR TITLE:hemostasis) AND (TITLE:postoperative OR TITLE:perioperative OR TITLE:surgery)', 'monitoring': '(TITLE:deterioration OR TITLE:warning OR TITLE:vital OR TITLE:wearable) AND (ABSTRACT:postoperative OR ABSTRACT:surgical)'})
