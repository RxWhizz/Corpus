"""Unit tests for Open Access source discovery, deduplication, and layer classification."""

import discover_oa_sources


def test_classify_layer_separates_exact_rods_stars_and_other_materials():
    assert discover_oa_sources.classify_layer("One-pot synthesis of Au@SiO2 core-shell nanoparticles") == "real_exact"
    assert discover_oa_sources.classify_layer("Silica-coated gold nanorods for photothermal therapy") == "real_near_rods"
    assert discover_oa_sources.classify_layer("Gold nanostar@SiO2 for SERS sensing") == "real_near_stars"
    assert discover_oa_sources.classify_layer("Mesoporous Ag@SiO2 core-shell antimicrobial spheres", profile="others") == "real_near_ag_sio2"
    assert discover_oa_sources.classify_layer("Superparamagnetic Fe3O4@SiO2 core-shell nanospheres", profile="others") == "real_near_fe3o4_sio2"
    assert discover_oa_sources.classify_layer("Photocatalytic Au@TiO2 core-shell nanostructures", profile="others") == "real_near_au_tio2"


def test_discover_sources_deduplicates_existing_and_filters_restricted_licenses(tmp_path):
    existing = tmp_path / "sources_existing.csv"
    existing.write_text(
        "source_id,title,url,pdf_url,doi,license,license_url,license_status,publisher,dataset_layer\n"
        "PMC1111111,Existing,https://pmc/PMC1111111,https://s3/PMC1111111.pdf,10.1000/exist,CC BY 4.0,https://cc,accepted,MDPI,real_exact\n",
        encoding="utf-8",
    )
    fake_hits = [
        {"pmcid": "PMC1111111", "doi": "10.1000/exist", "title": "Au@SiO2 TEM duplicate", "license": "CC BY 4.0"},
        {"pmcid": "PMC2222222", "doi": "10.1000/nc", "title": "Au@SiO2 TEM restricted", "license": "CC BY-NC 4.0"},
        {"pmcid": "PMC3333333", "doi": "10.1000/rod", "title": "Silica-coated gold nanorod TEM", "license": "CC BY 4.0"},
        {"pmcid": "PMC4444444", "doi": "10.1000/exact", "title": "Synthesis of Au@SiO2 core-shell nanoparticles TEM", "license": "CC BY 4.0", "journalTitle": "Nanomaterials"},
    ]

    rows, stats = discover_oa_sources.discover_sources(
        profile="coreshell",
        limit=10,
        existing_globs=(),
        exact_only=True,
        sleep_s=0.0,
        search_fn=lambda _q: fake_hits,
        pdf_check_fn=lambda pmcid: f"https://pmc-oa-opendata.s3.amazonaws.com/{pmcid}.1/{pmcid}.1.pdf",
        xml_license_fn=None,
    )
    assert [r["source_id"] for r in rows] == ["PMC1111111", "PMC4444444"]
    assert stats["skipped_restricted_license"] >= 1
    assert stats["skipped_non_exact_layer"] >= 1
