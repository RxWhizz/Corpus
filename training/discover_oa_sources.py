"""Discover new Open Access TEM core-shell articles from Europe PMC & PMC OA S3.

Deduplicates against existing ``configs/sources_au_sio2*.csv`` lists by PMCID and DOI,
verifies direct PDF availability, classifies ``dataset_layer``, and writes a CSV ready
for ``training/ingest_sources.py``.
"""

import argparse
import csv
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = [
    "source_id",
    "title",
    "url",
    "pdf_url",
    "doi",
    "license",
    "license_url",
    "license_status",
    "publisher",
    "dataset_layer",
]

CORESHELL_QUERIES = [
    '(TITLE:"Au@SiO2" OR ABSTRACT:"Au@SiO2") AND TEM AND OPEN_ACCESS:y',
    '(TITLE:"silica-coated gold" OR ABSTRACT:"silica-coated gold") AND TEM AND OPEN_ACCESS:y',
    '(TITLE:"gold@silica" OR ABSTRACT:"gold@silica" OR TITLE:"Au-SiO2" OR ABSTRACT:"Au-SiO2") AND TEM AND OPEN_ACCESS:y',
    '(TITLE:"SHINERS" OR ABSTRACT:"shell-isolated nanoparticle") AND ("silica" OR "SiO2") AND TEM AND OPEN_ACCESS:y',
    '(TITLE:"Au@mSiO2" OR ABSTRACT:"Au@mSiO2" OR ABSTRACT:"mesoporous silica-coated gold") AND TEM AND OPEN_ACCESS:y',
    '(ABSTRACT:"Au core" AND ABSTRACT:"SiO2 shell") AND TEM AND OPEN_ACCESS:y',
    '(TITLE:"core-shell" AND TITLE:"gold" AND TITLE:"silica") AND TEM AND OPEN_ACCESS:y',
    '"Au@SiO2" AND "core-shell" AND TEM AND OPEN_ACCESS:y',
    '"Au@SiO2" AND "shell thickness" AND TEM AND OPEN_ACCESS:y',
    '"silica-coated gold nanoparticles" AND "TEM" AND OPEN_ACCESS:y',
    '"gold nanoparticles" AND "silica shell" AND "core-shell" AND "TEM" AND OPEN_ACCESS:y',
    '"SHINERS" AND "Au" AND "SiO2" AND "TEM" AND OPEN_ACCESS:y',
    '"Au@mSiO2" AND "TEM" AND OPEN_ACCESS:y',
]

OTHERS_QUERIES = [
    '(TITLE:"Ag@SiO2" OR ABSTRACT:"Ag@SiO2" OR TITLE:"silica-coated silver") AND TEM AND OPEN_ACCESS:y',
    '(TITLE:"Fe3O4@SiO2" OR ABSTRACT:"Fe3O4@SiO2") AND TEM AND OPEN_ACCESS:y',
    '(TITLE:"Au@TiO2" OR ABSTRACT:"Au@TiO2" OR TITLE:"gold@titania") AND TEM AND OPEN_ACCESS:y',
    '(TITLE:"yolk-shell" OR ABSTRACT:"yolk-shell") AND ("Au@SiO2" OR ("silica" AND "gold")) AND TEM AND OPEN_ACCESS:y',
    '(TITLE:"gold nanostar" OR ABSTRACT:"AuNS@SiO2") AND ("silica" OR "SiO2") AND TEM AND OPEN_ACCESS:y',
    '(TITLE:"gold nanorod" OR ABSTRACT:"AuNR@SiO2" OR ABSTRACT:"GNR@SiO2") AND ("silica" OR "SiO2") AND TEM AND OPEN_ACCESS:y',
    '(TITLE:"Au@Ag" OR TITLE:"Au@Pt" OR TITLE:"Au@Pd") AND "core-shell" AND TEM AND OPEN_ACCESS:y',
    '"Ag@SiO2" AND "core-shell" AND "TEM" AND OPEN_ACCESS:y',
    '"Fe3O4@SiO2" AND "core-shell" AND "TEM" AND OPEN_ACCESS:y',
    '"Au@TiO2" AND "core-shell" AND "TEM" AND OPEN_ACCESS:y',
    '("Pt@SiO2" OR "Pd@SiO2" OR "Cu@SiO2") AND "TEM" AND OPEN_ACCESS:y',
    '("AuNR@SiO2" OR "GNR@SiO2" OR "AuNR@mSiO2") AND "TEM" AND OPEN_ACCESS:y',
    '("AuNS@SiO2" OR "gold nanostars" AND "silica shell") AND "TEM" AND OPEN_ACCESS:y',
]

CC_BY_URL_RE = re.compile(r"creativecommons\.org/licenses/by/([0-9.]+)/?", re.I)


def load_existing_ids(patterns):
    """Collect known PMCIDs and lowercased DOIs across existing CSV manifests."""
    pmcids = set()
    dois = set()
    for pattern in patterns:
        for path in sorted(ROOT.glob(pattern)):
            if not path.is_file():
                continue
            with path.open(newline="", encoding="utf-8-sig") as handle:
                for row in csv.DictReader(handle):
                    sid = (row.get("source_id") or "").strip().upper()
                    doi = (row.get("doi") or "").strip().lower()
                    if sid:
                        pmcids.add(sid)
                    if doi:
                        dois.add(doi)
    return pmcids, dois


def classify_layer(title, abstract="", profile="coreshell"):
    """Assign ``dataset_layer`` based on material & morphology cues."""
    text = f"{title} {abstract}".lower()
    if any(k in text for k in ("nanostar", "auns@sio2", "star-shaped")):
        return "real_near_stars"
    if any(k in text for k in ("nanorod", "aunr@sio2", "gnr@sio2", "gold rod")):
        return "real_near_rods"
    if any(k in text for k in ("fe3o4@sio2", "magnetite", "iron oxide@sio2", "silica-coated iron oxide")):
        return "real_near_fe3o4_sio2"
    if any(k in text for k in ("ag@sio2", "silica-coated silver", "silver@silica")):
        return "real_near_ag_sio2"
    if any(k in text for k in ("au@tio2", "gold@titania", "tio2 shell")):
        return "real_near_au_tio2"
    if any(k in text for k in ("yolk-shell", "yolk@shell", "au@ag", "au@pt", "au@pd")):
        return "real_near_other_coreshell"
    if profile == "coreshell":
        if any(
            k in text
            for k in (
                "au@sio2",
                "au@msio2",
                "gold@silica",
                "silica-coated gold",
                "shiners",
                "shell-isolated",
                "au-sio2",
                "au core",
                "silica shell",
                "gold",
                "silica",
                "core-shell",
                "core–shell",
                "sers",
                "plasmon",
                "nanoparticle",
            )
        ):
            return "real_exact"
        return "real_near"
    return "real_near_other_coreshell"


def parse_license(record):
    """Normalize Europe PMC open-access license metadata."""
    lic_raw = str(record.get("license") or "").strip()
    lower = lic_raw.lower()
    if "cc by-nc" in lower or "cc-by-nc" in lower or "cc by-nd" in lower or "cc-by-nd" in lower:
        return lic_raw, "", "rejected_for_public_corpus"
    if "cc by" in lower or "cc-by" in lower or lower == "cc0":
        ver = "3.0" if "3.0" in lower else "4.0"
        if lower == "cc0":
            return "CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/", "accepted"
        return f"CC BY {ver}", f"https://creativecommons.org/licenses/by/{ver}/", "accepted"
    # Europe PMC OA API often leaves `license` blank on search hits even for CC BY articles;
    # inspect fullTextUrlList or mark needs_review unless explicitly verified.
    return lic_raw or "OA (verify license)", "", "needs_review"


def has_tem_relevance(title, abstract=""):
    text = f"{title} {abstract}".lower()
    if re.search(
        r"\b(tem|transmission electron microscop|core[-– ]shell|au@sio2|au@msio2|shiners|shell[- ]isolated|silica|gold|nanoparticle|nanostructure|nanosphere|nanorod|nanostar|ag@sio2|fe3o4@sio2|au@tio2|yolk[- ]shell|au@ag|au@pt|au@pd|sers|plasmon)\b",
        text,
    ):
        return True
    return False


def fetch_json(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "Corpus-OA-Discovery/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_pmc_s3_pdf(pmcid, timeout=6):
    """Verify whether the official PMC Open Access S3 bucket serves a PDF for ``pmcid``."""
    for rev in (1, 2):
        url = f"https://pmc-oa-opendata.s3.amazonaws.com/{pmcid}.{rev}/{pmcid}.{rev}.pdf"
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Corpus-OA-Discovery/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    return url
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
            continue
    return ""


def fetch_pmc_license_from_xml_head(pmcid, timeout=6):
    """Inspect the PMC OA S3 JATS XML header for exact Creative Commons license URL."""
    for rev in (1, 2):
        url = f"https://pmc-oa-opendata.s3.amazonaws.com/{pmcid}.{rev}/{pmcid}.{rev}.xml"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Corpus-OA-Discovery/1.0", "Range": "bytes=0-12287"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                head = resp.read().decode("utf-8", errors="ignore")
            lower = head.lower()
            if "by-nc" in lower or "by-nd" in lower:
                return "CC BY-NC/ND", "", "rejected_for_public_corpus"
            match = CC_BY_URL_RE.search(head)
            if match:
                ver = match.group(1)
                return f"CC BY {ver}", f"https://creativecommons.org/licenses/by/{ver}/", "accepted"
            if "creativecommons.org/publicdomain/zero" in lower:
                return "CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/", "accepted"
            return "OA (verify license)", "", "needs_review"
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
            continue
    return "OA (verify license)", "", "needs_review"


def search_europe_pmc(query, page_size=100, max_pages=3):
    results = []
    cursor = "*"
    for _ in range(max_pages):
        params = urllib.parse.urlencode(
            {
                "query": query,
                "format": "json",
                "pageSize": page_size,
                "resultType": "lite",
                "cursorMark": cursor,
            }
        )
        data = fetch_json(f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?{params}", timeout=20)
        batch = (data.get("resultList") or {}).get("result") or []
        results.extend(batch)
        next_cursor = data.get("nextCursorMark")
        if not batch or not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
    return results


def discover_sources(
    profile="coreshell",
    limit=35,
    existing_globs=("configs/sources_au_sio2*.csv", "configs/sources_other_coreshell*.csv"),
    exact_only=False,
    require_s3_pdf=True,
    allow_needs_review_license=False,
    sleep_s=0.0,
    workers=12,
    search_fn=search_europe_pmc,
    pdf_check_fn=check_pmc_s3_pdf,
    xml_license_fn=fetch_pmc_license_from_xml_head,
):
    known_pmcids, known_dois = load_existing_ids(existing_globs)
    queries = CORESHELL_QUERIES if profile == "coreshell" else OTHERS_QUERIES
    selected = []
    seen_pmcids = set(known_pmcids)
    seen_dois = set(known_dois)
    stats = Counter()
    candidates = []

    for q_idx, query in enumerate(queries, start=1):
        try:
            hits = search_fn(query)
        except Exception as exc:
            stats["query_errors"] += 1
            print(f"[warn] query {q_idx} failed: {exc}", flush=True)
            continue
        for hit in hits:
            stats["hits_scanned"] += 1
            pmcid = str(hit.get("pmcid") or "").strip().upper()
            doi = str(hit.get("doi") or "").strip().lower()
            if not pmcid or not pmcid.startswith("PMC"):
                stats["skipped_no_pmcid"] += 1
                continue
            if pmcid in seen_pmcids or (doi and doi in seen_dois):
                stats["skipped_duplicate"] += 1
                continue

            title = re.sub(r"\s+", " ", str(hit.get("title") or "")).strip().rstrip(".")
            abstract = str(hit.get("abstractText") or "")
            if not title or not has_tem_relevance(title, abstract):
                stats["skipped_irrelevant"] += 1
                continue

            layer = classify_layer(title, abstract, profile=profile)
            if exact_only and layer != "real_exact":
                stats["skipped_non_exact_layer"] += 1
                continue

            seen_pmcids.add(pmcid)
            if doi:
                seen_dois.add(doi)
            candidates.append((pmcid, doi, title, layer, hit))

    def _verify(item):
        pmcid, doi, title, layer, hit = item
        pdf_url = pdf_check_fn(pmcid) if require_s3_pdf else f"https://pmc-oa-opendata.s3.amazonaws.com/{pmcid}.1/{pmcid}.1.pdf"
        if not pdf_url:
            return ("skipped_no_s3_pdf", None)
        lic, lic_url, lic_status = parse_license(hit)
        if lic_status == "needs_review" and xml_license_fn is not None:
            lic, lic_url, lic_status = xml_license_fn(pmcid)
        if lic_status == "rejected_for_public_corpus":
            return ("skipped_restricted_license", None)
        if lic_status != "accepted" and not allow_needs_review_license:
            return ("skipped_unverified_license", None)
        publisher = str(
            (hit.get("journalInfo") or {}).get("journal", {}).get("title")
            or hit.get("journalTitle")
            or ""
        ).strip()
        return (
            "ok",
            {
                "source_id": pmcid,
                "title": title,
                "url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
                "pdf_url": pdf_url,
                "doi": doi,
                "license": lic,
                "license_url": lic_url,
                "license_status": lic_status,
                "publisher": publisher,
                "dataset_layer": layer,
            },
        )

    probe_pool = candidates[: max(limit * 4, 240)]
    if workers > 1 and len(probe_pool) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            verified = list(pool.map(_verify, probe_pool))
    else:
        verified = [_verify(item) for item in probe_pool]

    for status, record in verified:
        if len(selected) >= limit:
            break
        if status != "ok" or record is None:
            stats[status] += 1
            continue
        selected.append(record)
        stats[f"accepted_{record['dataset_layer']}"] += 1

    return selected, dict(stats)


def write_sources_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", choices=["coreshell", "others"], default="coreshell")
    parser.add_argument("--limit", type=int, default=35)
    parser.add_argument("--out", required=True)
    parser.add_argument("--exact-only", action="store_true", help="Keep only real_exact Au@SiO2 articles.")
    parser.add_argument("--allow-needs-review-license", action="store_true")
    parser.add_argument("--report", default="", help="Optional JSON summary path.")
    args = parser.parse_args()

    rows, stats = discover_sources(
        profile=args.profile,
        limit=args.limit,
        exact_only=args.exact_only,
        allow_needs_review_license=args.allow_needs_review_license,
    )
    write_sources_csv(args.out, rows)
    summary = {
        "ok": True,
        "profile": args.profile,
        "selected": len(rows),
        "out": args.out,
        "layers": dict(Counter(r["dataset_layer"] for r in rows)),
        "stats": stats,
    }
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
