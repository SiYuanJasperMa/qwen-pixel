"""Wait for frozen validation, then run the explicit single-output image baseline."""
import json
from pathlib import Path
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
deadline = time.time() + 7200
while not (BASE / 'inputs/editval200_v1/manifest.json').exists():
    if time.time() > deadline: raise TimeoutError('EditVal assets not ready')
    time.sleep(20)
command = [sys.executable, str(BASE / 'run_qwen_image_baseline.py'),
           '--model-view', str(BASE / 'model_view/Qwen-Image-2.1'),
           '--tasks', str(BASE / 'inputs/editval200_v1/tasks.jsonl'),
           '--out', str(BASE / 'runs/editval200_image_outputs_v1'),
           '--gpu', '3', '--steps', '40', '--seed', '42']
print(json.dumps({'frozen_validation_ready': True, 'command': command}), flush=True)
subprocess.run(command, check=True)
