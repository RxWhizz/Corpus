import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

TRAINING = Path(__file__).resolve().parents[1] / "training"

CHECK = """
import torch
from train_maskrcnn_baseline import _eval_loss, build_maskrcnn_model

torch.manual_seed(0)
model = build_maskrcnn_model(pretrained=False, min_size=96, max_size=128)
before = {key: value.clone() for key, value in model.state_dict().items()}
masks = torch.zeros(1, 96, 96, dtype=torch.uint8)
masks[0, 20:60, 20:60] = 1
target = {"boxes": torch.tensor([[20.0, 20.0, 59.0, 59.0]]), "labels": torch.tensor([1]), "masks": masks}
loss = _eval_loss(model, [((torch.rand(3, 96, 96),), (target,))], torch.device("cpu"))
assert loss > 0
changed = [key for key, value in model.state_dict().items() if not torch.equal(value, before[key])]
assert not changed, changed
model.train()
assert all(module.training for module in model.modules())
"""


@pytest.mark.skipif(
    not (importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision")),
    reason="needs torch and torchvision",
)
def test_validation_loss_leaves_the_model_unchanged():
    # A separate process keeps torch out of the tests that check Corpus runs without it.
    # MKL_CBWR is the setting the app uses: without it some CPUs crash inside MKL.
    env = {**os.environ, "MKL_CBWR": "COMPATIBLE", "PYTHONPATH": str(TRAINING)}
    done = subprocess.run([sys.executable, "-c", CHECK], env=env, capture_output=True, text=True, timeout=170)
    assert done.returncode == 0, done.stderr[-2000:]
