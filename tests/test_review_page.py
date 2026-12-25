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
globalThis.document={getElementById:id=>els[id]??=stub(),createElementNS:stub,querySelectorAll:()=>[]};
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


def run(steps):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    script = PAGE.read_text(encoding="utf-8").split("<script>")[1].split("</script>")[0]
    done = subprocess.run(
        ["node", "-"], input=HARNESS % (script, steps), capture_output=True, text=True, timeout=30, check=False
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


def test_an_unpaired_outline_needs_a_second_approval():
    steps = f"key('1');shape({TRIANGLE});await key('a')"
    assert run(steps)["saved"] == []
    assert run(steps + ";await key('a')")["saved"] == [["one", ["SiO2_outer", "Au_core", "Au_core"]]]


def test_corrections_to_a_reviewed_image_are_saved_on_leaving_it():
    result = run(f"await key('a');await key('ArrowLeft');key('1');shape({TRIANGLE});key('2');shape({TRIANGLE});await key('ArrowRight')")
    # The first correction is unpaired only while drawing; leaving saves the finished pair.
    assert [len(labels) for _, labels in result["saved"]] == [2, 4]
    assert result["index"] == 1
