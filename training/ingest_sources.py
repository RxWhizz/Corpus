import argparse
import csv
import hashlib
import json
import re
import shutil
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCES = ROOT / "sources.csv"
DEFAULT_OUT = ROOT / "data" / "external" / "papers"
DEFAULT_REPORT = ROOT / "reports" / "license_audit.md"

OFFICIAL_DOMAIN_HINTS = (
    "ncbi.nlm.nih.gov",
    "pmc.ncbi.nlm.nih.gov",
    "mdpi.com",
    "mdpi-res.com",
    "frontiersin.org",
    "springer.com",
    "nature.com",
    "zenodo.org",
    "figshare.com",
    "datadryad.org",
    "thno.org",
    "sciopen.com",
    "cell.com",
    "aip.org",
    "pubs.rsc.org",
)

BLOCKED_DOMAIN_HINTS = (
    "sci-hub",
    "annas-archive",
    "annasarchive",
    "libgen",
    "researchgate.net",
    "academia.edu",
)

PUBLIC_LICENSE_HINTS = ("cc by", "cc-by", "cc0", "public domain", "creativecommons.org/licenses/by/")
BLOCKED_LICENSE_HINTS = ("cc by-nc", "cc-by-nc", "cc by-nd", "cc-by-nd", "noncommercial", "no derivatives")


def now_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_name(value, fallback="source"):
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "")).strip("_")
    return cleaned[:100] or fallback


def source_id(row, index):
    raw = row.get("source_id") or row.get("id") or row.get("doi") or row.get("url") or f"source_{index}"
    return safe_name(raw, f"source_{index}")


def domain_for(url):
    return urllib.parse.urlparse(url).netloc.lower().replace("www.", "")


def is_official_domain(domain):
    return any(domain == hint or domain.endswith("." + hint) for hint in OFFICIAL_DOMAIN_HINTS)


def is_blocked_domain(domain):
    return any(hint in domain for hint in BLOCKED_DOMAIN_HINTS)


def license_status(row):
    text = " ".join(str(row.get(key, "")) for key in ("license", "license_url", "rights", "usage_terms")).lower()
    declared = str(row.get("license_status", "")).strip().lower()
    if declared in {"accepted", "verified", "public", "cc_by", "cc0"}:
        return "accepted"
    if any(hint in text for hint in BLOCKED_LICENSE_HINTS):
        return "rejected_for_public_corpus"
    if any(hint in text for hint in PUBLIC_LICENSE_HINTS):
        return "accepted"
    return "needs_review"


def normalize_pdf_url(row):
    url = (row.get("pdf_url") or row.get("download_url") or row.get("url") or "").strip()
    doi = (row.get("doi") or "").strip()
    if not url and doi:
        url = "https://doi.org/" + doi.removeprefix("doi:")
    if url and not re.match(r"^https?://", url, flags=re.I):
        url = "https://" + url
    return url


def read_sources(path):
    with Path(path).open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def download_pdf(url, target, timeout=90):
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Corpus legal OA ingestion",
            "Accept": "application/pdf,text/html;q=0.8,*/*;q=0.5",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read()
        final_url = response.geturl()
        content_type = response.headers.get("content-type", "")
    if not data.startswith(b"%PDF"):
        raise ValueError(f"not a PDF response from {final_url}; content_type={content_type}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return final_url, content_type


def copy_local_pdf(path, target):
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(path)
    if source.suffix.lower() != ".pdf":
        raise ValueError(f"not a PDF file: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def gate_source(row):
    url = normalize_pdf_url(row)
    local_path = (row.get("local_path") or row.get("file") or "").strip()
    domain = domain_for(url) if url else "local"
    status = license_status(row)
    errors = []
    warnings = []
    if url and is_blocked_domain(domain):
        errors.append("blocked_domain")
    if url and not is_official_domain(domain):
        warnings.append("unrecognized_official_domain")
    if status != "accepted":
        warnings.append(f"license_status_{status}")
    if not url and not local_path:
        errors.append("missing_url_or_local_path")
    return {"url": url, "local_path": local_path, "domain": domain, "license_status": status, "errors": errors, "warnings": warnings}


def ingest_sources(sources_csv, out_dir, dry_run=False, allow_needs_review=False, sleep=0.5):
    rows = read_sources(sources_csv)
    out_dir = Path(out_dir)
    source_manifest = []
    download_manifest = []
    for index, row in enumerate(rows, start=1):
        sid = source_id(row, index)
        gate = gate_source(row)
        can_download = not gate["errors"] and (gate["license_status"] == "accepted" or allow_needs_review)
        status = "blocked"
        error = ";".join(gate["errors"])
        target = out_dir / f"{sid}.pdf"
        final_url = gate["url"]
        content_type = ""
        checksum = ""
        size = 0
        if can_download and not dry_run:
            try:
                if gate["local_path"]:
                    copy_local_pdf(gate["local_path"], target)
                else:
                    final_url, content_type = download_pdf(gate["url"], target)
                    time.sleep(max(0.0, sleep))
                checksum = file_sha256(target)
                size = target.stat().st_size
                status = "downloaded"
            except Exception as exc:
                status = "failed"
                error = str(exc)
        elif can_download and dry_run:
            status = "would_download"

        source_manifest.append(
            {
                "source_id": sid,
                "title": row.get("title", ""),
                "doi": row.get("doi", ""),
                "url": gate["url"],
                "domain": gate["domain"],
                "license": row.get("license", ""),
                "license_url": row.get("license_url", ""),
                "license_status": gate["license_status"],
                "publisher": row.get("publisher", ""),
                "dataset_layer": row.get("dataset_layer", row.get("layer", "")),
                "status": status,
                "reason": ";".join(gate["errors"] + gate["warnings"]),
                "accessed_at": now_iso(),
            }
        )
        download_manifest.append(
            {
                "source_id": sid,
                "requested_url": gate["url"],
                "final_url": final_url,
                "local_path": gate["local_path"],
                "output_pdf": str(target) if status in {"downloaded", "would_download"} else "",
                "status": status,
                "bytes": size,
                "sha256": checksum,
                "content_type": content_type,
                "error": error,
            }
        )

    write_csv(out_dir / "source_manifest.csv", source_manifest, source_manifest[0].keys() if source_manifest else ["source_id"])
    write_csv(out_dir / "download_manifest.csv", download_manifest, download_manifest[0].keys() if download_manifest else ["source_id"])
    (out_dir / "ingest_summary.json").write_text(
        json.dumps(
            {
                "sources": len(rows),
                "downloaded": sum(1 for row in download_manifest if row["status"] == "downloaded"),
                "blocked": sum(1 for row in download_manifest if row["status"] == "blocked"),
                "failed": sum(1 for row in download_manifest if row["status"] == "failed"),
                "dry_run": dry_run,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"source_manifest": out_dir / "source_manifest.csv", "download_manifest": out_dir / "download_manifest.csv", "rows": download_manifest}


def write_license_audit(report_path, result):
    rows = result["rows"]
    lines = [
        "# Corpus License Audit",
        "",
        f"- Sources: {len(rows)}",
        f"- Downloaded: {sum(1 for row in rows if row['status'] == 'downloaded')}",
        f"- Blocked: {sum(1 for row in rows if row['status'] == 'blocked')}",
        f"- Failed: {sum(1 for row in rows if row['status'] == 'failed')}",
        "",
        "## Downloads",
    ]
    for row in rows:
        lines.append(f"- {row['source_id']}: {row['status']} | {row.get('requested_url', '')} | {row.get('error', '')}")
    lines.extend(
        [
            "",
            "## Policy",
            "- Only official/open sources should be downloaded automatically.",
            "- NC/ND or unclear-license sources must stay outside public_demo until reviewed.",
            "- Mirrors such as ResearchGate, Academia, Annas Archive, Sci-Hub and LibGen are blocked.",
        ]
    )
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Ingest legal/open PDF sources into Corpus data/external.")
    parser.add_argument("--sources", default=str(DEFAULT_SOURCES), help="CSV with url/pdf_url/local_path/doi/license columns.")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-needs-review", action="store_true", help="Download sources with unclear licenses into private review only.")
    parser.add_argument("--sleep", type=float, default=0.5)
    args = parser.parse_args()
    result = ingest_sources(args.sources, args.out, dry_run=args.dry_run, allow_needs_review=args.allow_needs_review, sleep=args.sleep)
    write_license_audit(args.report, result)
    print(
        {
            "ok": True,
            "source_manifest": str(result["source_manifest"]),
            "download_manifest": str(result["download_manifest"]),
            "report": args.report,
            "downloads": sum(1 for row in result["rows"] if row["status"] == "downloaded"),
            "blocked": sum(1 for row in result["rows"] if row["status"] == "blocked"),
            "failed": sum(1 for row in result["rows"] if row["status"] == "failed"),
        }
    )


if __name__ == "__main__":
    main()
