## Network Booster: RL Policy + Mask Packet Generator

### Setup (Windows PowerShell)

```powershell
# In repo root
python -m venv .venv
. .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If Gym installation fails, use Python 3.10 or 3.11.

### Train PPO on toy env

```powershell
python .\train\ppo_train.py
```

Artifacts:
- `ppo_network_policy.zip` (SB3 model)

### Export to ONNX and run inference

```powershell
python .\train\export_onnx.py
python .\train\inference_example.py
```

Artifacts:
- `ppo_network_policy.onnx`

### Train Mask-Packet LSTM (toy)

```powershell
python .\models\mask_generator.py
```

This trains on synthetic data. Replace with your app-specific sequences.

### Notes
- Env: `envs/network_env.py` is a toy; replace with ns-3/mahimahi for realism.
- Use ONNX Runtime in your transport loop to get actions per control interval.


