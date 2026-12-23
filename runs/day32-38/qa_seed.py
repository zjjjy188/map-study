"""复用上一轮单卡推理和计分代码，按种子隔离输出。"""
from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"day26-31"))
import common
from qa import run

seed = int(sys.argv[1])
assert seed in (2024, 2025)
common.OUT = Path(__file__).resolve().parent / str(seed)
meta = json.loads((common.OUT/"train.json").read_text())
assert meta["seed"] == seed
assert common.digest(common.OUT/"adapter.safetensors")==meta["adapter_sha256"]
m,p = common.setup()
common.attach(m, restore=True)
m.eval()
run(m,p,"lora")
