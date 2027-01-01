"""Runs the review page's own script in Node with a minimal page around it."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "training" / "review_proposals.html"
HARNESS = """
const saved=[],els={};
const stub=()=>({style:{},classList:{toggle(){}},setAttribute(){},append(){},replaceChildren(){},
  getScreenCTM:()=>({a:1,inverse:()=>({})}),textContent:''});
globalThis.window=globalThis;
Object.defineProperty(globalThis,'localStorage',{value:{getItem:()=>'%s',setItem(){}}});
Object.defineProperty(globalThis,'navigator',{value:{language:'en-US'}});
globalThis.document={documentElement:{},getElementById:id=>els[id]??=stub(),createElementNS:stub,querySelectorAll:()=>[]};
globalThis.DOMPoint=class{constructor(x,y){this.x=x;this.y=y}matrixTransform(){return this}};
globalThis.Image=class{constructor(){this.dataset={}}set src(_){this.naturalWidth=this.naturalHeight=100;this.onload&&this.onload()}};
const square=(label,a,b)=>({label,points:[[a,a],[b,a],[b,b],[a,b]]});
const tasks=['one','two'].map(id=>({id,file:id+'.png',source:'',choice:'core_shell_candidate',reviewed:false,
  polygons:[square('SiO2_outer',10,40),square('Au_core',20,30)]}));
globalThis.fetch=async(url,options)=>{if(url=='/save')saved.push(JSON.parse(options.body));return{ok:true,json:async()=>tasks}};
const tick=()=>new Promise(r=>setTimeout(r));
const shape=(...points)=>points.forEach(([x,y])=>svg.onpointerdown({clientX:x,clientY:y}));
%s
(async()=>{await tick();%s;await tick();
console.log(JSON.stringify({saved:saved.map(s=>[s.id,s.polygons.map(p=>p.label)]),index:i,message:$('msg').textContent}))})();
"""
TRIANGLE = "[60,60],[90,60],[90,90]"


def run(steps, language="es"):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    script = PAGE.read_text(encoding="utf-8").split("<script>")[1].split("</script>")[0]
    done = subprocess.run(
        ["node", "-"],
        input=HARNESS % (language, script, steps),
        capture_output=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_open_drawings_are_saved_when_approving():
    result = run(f"key('1');shape({TRIANGLE});key('2');shape({TRIANGLE});await key('a')")
    assert result["saved"] == [["one", ["SiO2_outer", "Au_core", "Au_core", "SiO2_outer"]]]
    assert result["index"] == 1


def test_a_drawing_with_too_few_points_blocks_saving_and_says_so():
    result = run("key('1');shape([60,60],[90,60]);await key('a')")
    assert result["saved"] == []
    assert "3 puntos" in result["message"]


def test_the_page_speaks_english_and_saves_the_same():
    steps = f"key('1');shape({TRIANGLE});key('2');shape({TRIANGLE});await key('a')"
    spanish, english = run(steps, "es"), run(steps, "en")
    assert "Guardada (núcleos: 2" in spanish["message"]
    assert "Saved (cores: 2" in english["message"]
    assert english["saved"] == spanish["saved"]


def test_changing_the_language_rewrites_the_message_on_screen():
    result = run("key('1');shape([60,60],[90,60]);key('a');els.lang.value='en';els.lang.blur=()=>{};els.lang.onchange()")
    assert "at least 3 points" in result["message"]


def test_an_unpaired_outline_needs_a_second_approval():
    steps = f"key('1');shape({TRIANGLE});await key('a')"
    assert run(steps)["saved"] == []
    assert run(steps + ";await key('a')")["saved"] == [["one", ["SiO2_outer", "Au_core", "Au_core"]]]


def test_corrections_to_a_reviewed_image_are_saved_on_leaving_it():
    result = run(f"await key('a');await key('ArrowLeft');key('1');shape({TRIANGLE});key('2');shape({TRIANGLE});await key('ArrowRight')")
    # The first correction is unpaired only while drawing; leaving saves the finished pair.
    assert [len(labels) for _, labels in result["saved"]] == [2, 4]
    assert result["index"] == 1


def test_zoom_reset_hide_and_vertex_editing():
    steps = (
        "svg.onwheel({deltaY:-100,clientX:50,clientY:50,preventDefault(){}});"
        "const zoomedW=view.w;"
        "key('0');"
        "const resetW=view.w;"
        "key('h');const hidden=hideOverlays;key('h');"
        "sel=0;const beforePts=T[0].polygons[0].points.length;"
        "insertVertexOnEdge(0,[25,10]);const afterInsert=T[0].polygons[0].points.length;"
        "deleteVertex(0,1);const afterDelete=T[0].polygons[0].points.length;"
        "if(!(zoomedW<100&&resetW===100&&hidden===true&&afterInsert===beforePts+1&&afterDelete===beforePts))"
        "throw new Error(JSON.stringify({zoomedW,resetW,hidden,beforePts,afterInsert,afterDelete}));"
    )
    result = run(steps)
    assert result["index"] == 0


def test_review_store_blind_mode_scale_clean_and_yolo_assist(tmp_path):
    import cv2
    import numpy as np
    import propose_masks_yolo
    import review_proposals

    from corpus.segmentation import SegmentationResult

    pkg = tmp_path / "pkg"
    (pkg / "images").mkdir(parents=True)
    img = np.full((120, 120, 3), 220, dtype=np.uint8)
    cv2.imwrite(str(pkg / "images" / "img_01.png"), img)
    tasks = [
        {
            "data": {"image": "/data/local-files/?d=img_01.png", "image_id": "img_01", "source_pdf": "art1.pdf"},
            "meta": {"image_id": "img_01", "width": 120, "height": 120},
            "predictions": [
                {
                    "result": [
                        {"type": "choices", "value": {"choices": ["core_shell_candidate"]}},
                        {
                            "type": "polygonlabels",
                            "original_width": 120,
                            "original_height": 120,
                            "value": {"points": [[20, 20], [80, 20], [80, 80], [20, 80]], "polygonlabels": ["SiO2_outer"]},
                        },
                    ]
                }
            ],
        }
    ]
    (pkg / "tasks.json").write_text(json.dumps(tasks), encoding="utf-8")

    # Blind mode hides predictions, blocks /assist/yolo, and records manual_from_scratch.
    blind_store = review_proposals.ReviewStore(pkg, blind=True)
    assert blind_store.capabilities()["blind"] is True
    assert blind_store.capabilities()["yolo_enabled"] is False
    assert blind_store.listing()[0]["polygons"] == []
    with pytest.raises(PermissionError):
        blind_store.assist_yolo({"id": "img_01"})

    # Scale calibration persists to scales.csv and flows into result.json.
    scale_entry = blind_store.save_scale({"id": "img_01", "scale_nm": 50, "scale_px": 100, "line": [10, 100, 110, 100]})
    assert scale_entry["nm_per_px"] == pytest.approx(0.5)
    assert (pkg / "scales.csv").exists()
    blind_store.save(
        {
            "id": "img_01",
            "choice": "core_shell_candidate",
            "width": 120,
            "height": 120,
            "polygons": [
                {"label": "Au_core", "points": [[40, 40], [60, 40], [60, 60], [40, 60]]},
                {"label": "SiO2_outer", "points": [[25, 25], [75, 25], [75, 75], [25, 75]]},
            ],
        }
    )
    saved = json.loads((pkg / "result.json").read_text(encoding="utf-8"))
    assert saved[0]["meta"]["annotation_origin"] == "manual_from_scratch"
    assert saved[0]["meta"]["nm_per_px"] == pytest.approx(0.5)

    # Clean endpoint returns a valid cleaned polygon.
    cleaned = blind_store.clean_polygon(
        {"id": "img_01", "width": 120, "height": 120, "points": [[20, 20], [80, 20], [80, 80], [20, 80]]}
    )
    assert len(cleaned["points"]) >= 3

    # Fake backend for live /assist/yolo and batch propose_masks_yolo.
    class FakeBackend:
        def predict(self, frame, **_kwargs):
            core_cnt = np.array([[[45, 45]], [[75, 45]], [[75, 75]], [[45, 75]]], dtype=np.int32)
            outer_cnt = np.array([[[25, 25]], [[95, 25]], [[95, 95]], [[25, 95]]], dtype=np.int32)
            return SegmentationResult(
                contours=[core_cnt, outer_cnt],
                classes=["Au_core", "SiO2_outer"],
                scores=[0.95, 0.92],
                backend="ai",
                method="yolo_seg+cleanup",
                review_required=True,
                model_version="v10_fake",
            )

    assist_store = review_proposals.ReviewStore(pkg, blind=False, yolo_backend=FakeBackend())
    assert assist_store.capabilities()["yolo_enabled"] is True
    proposed = assist_store.assist_yolo({"id": "img_01"})
    assert [p["label"] for p in proposed["polygons"]] == ["Au_core", "SiO2_outer"]

    out_pkg = tmp_path / "yolo_pkg"
    summary = propose_masks_yolo.build_yolo_proposal_package(pkg, out_pkg, backend=FakeBackend())
    assert summary["images"] == 1
    assert summary["cores"] == 1
    assert summary["outers"] == 1
    assert (out_pkg / "tasks.json").exists()
    assert (out_pkg / "overlays" / "img_01.png").exists()


def test_review_store_runs_the_model_with_auto_size(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    import review_proposals

    from corpus.segmentation import SegmentationResult

    seen = {}

    class FakeBackend:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def predict(self, frame, **_kwargs):
            return SegmentationResult(backend="ai", metadata={"imgsz": 512})

    (tmp_path / "images").mkdir()
    cv2.imwrite(str(tmp_path / "images" / "img_01.png"), np.full((60, 60, 3), 200, dtype=np.uint8))
    (tmp_path / "tasks.json").write_text('[{"data": {"image_id": "img_01"}, "meta": {}}]', encoding="utf-8")
    monkeypatch.setattr(review_proposals, "YOLOSegBackend", FakeBackend)
    store = review_proposals.ReviewStore(tmp_path, yolo_weights="best.pt")
    assert store.assist_yolo({"id": "img_01"})["imgsz"] == 512
    assert seen["auto_imgsz"] is True
    assert "iou_threshold" not in seen  # the page uses the same overlap as the app
