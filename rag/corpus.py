"""Finds and downloads open-access reviews from Europe PMC.

Every citation field comes from the Europe PMC record. Nothing is typed by hand,
and nothing is downloaded until a person writes "yes" in the `approved` column.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import httpx
import pandas as pd

from rag import config

LOGGER = logging.getLogger("surgialert.rag.corpus")
COLUMNS = (
    "topic", "approved", "pmcid", "title", "authors", "journal", "published",
    "license", "url", "retrieved", "sha256",
)
SKIP_SECTIONS = (
    "reference", "funding", "conflict", "competing", "acknowledg", "author contribution",
    "abbreviation", "supplementary", "data availability", "ethic", "consent",
)


def read_sources(path: Path = config.SOURCES_CSV) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=list(COLUMNS))
    first_line = path.read_text(encoding="utf-8-sig").splitlines()[0]
    separator = ";" if first_line.count(";") > first_line.count(",") else ","
    table = pd.read_csv(path, sep=separator, dtype=str, encoding="utf-8-sig").fillna("")
    missing = set(COLUMNS) - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return table


def write_sources(table: pd.DataFrame, path: Path = config.SOURCES_CSV) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table[list(COLUMNS)].to_csv(path, index=False, encoding="utf-8-sig")


def approved(table: pd.DataFrame) -> pd.DataFrame:
    return table[table["approved"].str.strip().str.lower() == "yes"]


def _usable(record: dict) -> bool:
    year = str(record.get("firstPublicationDate", ""))[:4]
    return bool(
        record.get("pmcid")
        and record.get("title")
        and record.get("isOpenAccess") == "Y"
        and str(record.get("license", "")).lower() in config.ALLOWED_LICENSES
        and year.isdigit() and int(year) >= config.MIN_YEAR
    )


def search_candidates(client: httpx.Client, existing: pd.DataFrame) -> pd.DataFrame:
    """Add new candidates. Rows already in the file (and your approvals) are kept."""
    rows = existing.to_dict("records")
    known = set(existing["pmcid"])
    for topic, query in config.TOPIC_QUERIES.items():
        full = f'{query} AND OPEN_ACCESS:y AND PUB_TYPE:review AND LICENSE:"cc by"'
        response = client.get(
            f"{config.EUROPE_PMC}/search",
            params={"query": full, "format": "json", "resultType": "core", "pageSize": 50},
        )
        response.raise_for_status()
        payload = response.json()
        if "resultList" not in payload:
            raise RuntimeError(f"Europe PMC refused the query: {payload.get('errMsg')}")
        added = 0
        for record in payload["resultList"].get("result", []):
            if added >= config.CANDIDATES_PER_TOPIC:
                break
            if not _usable(record) or record["pmcid"] in known:
                continue
            journal = record.get("journalInfo", {}).get("journal", {}).get("title", "")
            rows.append({
                "topic": topic, "approved": "", "pmcid": record["pmcid"],
                "title": re.sub(r"<[^>]+>", "", record["title"]).strip(),
                "authors": record.get("authorString", ""), "journal": journal,
                "published": record["firstPublicationDate"],
                "license": record["license"].lower(),
                "url": f"https://europepmc.org/article/PMC/{record['pmcid']}",
                "retrieved": "", "sha256": "",
            })
            known.add(record["pmcid"])
            added += 1
        LOGGER.info("%-13s %d new candidates", topic, added)
    return pd.DataFrame(rows, columns=list(COLUMNS))


def _text(element: ET.Element) -> str:
    """Text of an element without reference markers, tables, figures or formulas."""
    skipped = {"table-wrap", "fig", "disp-formula", "inline-formula", "supplementary-material"}
    parts = [element.text or ""]
    for child in element:
        is_reference = child.tag == "xref" and child.get("ref-type") == "bibr"
        if child.tag not in skipped and not is_reference:
            parts.append(_text(child))
        parts.append(child.tail or "")
    return "".join(parts)


def _clean(text: str) -> str:
    text = re.sub(r"[\[(]\s*[,;\u2013\u2014-]*\s*[\])]", "", text)  # empty brackets
    text = re.sub(r"\s+([.,;:])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_article(xml: str) -> list[dict]:
    """Turn a JATS article into [{"section": ..., "text": ...}]."""
    if "<!ENTITY" in xml:
        raise ValueError("XML with custom entities is refused")
    root = ET.fromstring(xml)
    sections: list[dict] = []

    def walk(element: ET.Element, title: str) -> None:
        paragraphs = []
        for child in element:
            if child.tag == "sec":
                heading = child.find("title")
                name = _clean(_text(heading)) if heading is not None else title
                if not any(word in name.lower() for word in SKIP_SECTIONS):
                    walk(child, name or title)
            elif child.tag == "p":
                paragraphs.append(_clean(_text(child)))
            elif child.tag in ("list", "list-item", "boxed-text"):
                walk(child, title)
        text = " ".join(p for p in paragraphs if p)
        if text:
            sections.append({"section": title, "text": text})

    for abstract in root.findall(".//front//abstract"):
        walk(abstract, "Abstract")
    body = root.find(".//body")
    if body is not None:
        walk(body, "Main text")
    return sections


def download(client: httpx.Client, table: pd.DataFrame,
             folder: Path = config.DOCUMENTS_DIR) -> tuple[pd.DataFrame, list[str]]:
    """Download the approved documents. Returns (updated table, failures)."""
    folder.mkdir(parents=True, exist_ok=True)
    table = table.copy()
    failures = []
    for index, row in approved(table).iterrows():
        pmcid = row["pmcid"].strip()
        try:
            if not re.fullmatch(r"PMC\d+", pmcid):
                raise ValueError("invalid PMCID")
            response = client.get(f"{config.EUROPE_PMC}/{pmcid}/fullTextXML")
            response.raise_for_status()
            sections = parse_article(response.text)
            words = sum(len(s["text"].split()) for s in sections)
            if words < 500:
                raise ValueError(f"only {words} words of text")
            content = json.dumps({"pmcid": pmcid, "sections": sections}, ensure_ascii=False)
            (folder / f"{pmcid}.json").write_text(content, encoding="utf-8")
            table.loc[index, "retrieved"] = date.today().isoformat()
            table.loc[index, "sha256"] = hashlib.sha256(content.encode("utf-8")).hexdigest()
            LOGGER.info("%s: %d words", pmcid, words)
        except (httpx.HTTPError, ValueError, ET.ParseError) as error:
            failures.append(f"{pmcid}: {error}")
    return table, failures


def write_report(table: pd.DataFrame, path: Path = config.SOURCES_REPORT) -> None:
    used = approved(table)
    used = used[used["retrieved"] != ""]
    lines = ["# Medical knowledge corpus", "",
             f"{len(used)} open-access documents from Europe PMC.", ""]
    for row in used.sort_values(["topic", "published"]).itertuples():
        lines.append(
            f"- **[{row.topic}]** {row.authors} *{row.title}* {row.journal}. "
            f"Published {row.published}. License: {row.license}. "
            f"Retrieved {row.retrieved}. <{row.url}>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")