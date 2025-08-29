import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import gradio as gr
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, JSONResponse

ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
	sys.path.insert(0, ROOT)

from train.evaluate_baseline_vs_ai import evaluate
from train.inference_example import PolicyRunner
from envs.network_env import SimpleNetEnv
from stable_baselines3 import PPO


def run_eval(n_episodes: int, model_zip: str) -> Tuple[str, "px.Figure", "px.Figure", "px.Figure", "px.Figure"]:
	paths = evaluate(n_episodes=int(n_episodes), model_zip=model_zip, out_prefix="results_ui")
	csv_path = paths["csv"]
	df = pd.read_csv(csv_path)
	fig1 = px.bar(df, x="episode", y="delivered_sum_bytes", color="variant", barmode="group",
				 title="Delivered bytes per episode")
	fig2 = px.line(df, x="episode", y="avg_srtt_ms", color="variant", title="Average SRTT (ms)")
	fig3 = px.line(df, x="episode", y="avg_loss", color="variant", title="Average loss")
	fig4 = px.line(df, x="episode", y="total_reward", color="variant", title="Total reward")
	return csv_path, fig1, fig2, fig3, fig4


def simulate(send_file: Optional[gr.File], mode: str) -> dict:
	data = b""
	if send_file is not None:
		with open(send_file.name, "rb") as f:
			data = f.read()
	use_ai = (mode == "ai_policy")
	res = {"size_bytes": len(data)}
	if use_ai and os.path.exists("ppo_network_policy.onnx"):
		try:
			runner = PolicyRunner("ppo_network_policy.onnx")
			action = runner.act(np.array([0.2, 0.1, 0.05, 0.3, 0.32, 0.01], dtype=np.float32))
			res["policy_action"] = action.tolist()
		except Exception as e:
			res["error"] = str(e)
	else:
		res["policy_action"] = [1.0, 1.0, 0.0]
	return res


def simulate_transfer(size_bytes: int, mode: str, seed: int = 42) -> dict:
	# Simulate a transfer through the toy env until delivered bytes exceed size_bytes
	env = SimpleNetEnv(max_steps=10_000)
	obs, _ = env.reset(seed=seed)
	policy = None
	if mode == "ai_policy" and os.path.exists("ppo_network_policy.zip"):
		try:
			policy = PPO.load("ppo_network_policy.zip")
		except Exception:
			policy = None
	delivered_total = 0.0
	steps = 0
	while delivered_total < size_bytes and steps < env.max_steps:
		if policy is None or mode == "baseline":
			action = np.array([1.0, 1.0, 0.0], dtype=np.float32)
		else:
			action, _ = policy.predict(obs, deterministic=True)
		obs, reward, terminated, truncated, info = env.step(action)
		delivered_total += float(info.get("delivered", 0.0)) * (env.interval_ms / 1000.0)
		steps += 1
		if terminated or truncated:
			break
	total_time_ms = steps * env.interval_ms
	return {"mode": mode, "size_bytes": int(size_bytes), "steps": steps, "simulated_time_ms": total_time_ms}


def app():
	with gr.Blocks(title="Network Booster (Gradio)") as demo:
		gr.Markdown("# Network Booster: Baseline vs AI (Gradio)")
		with gr.Row():
			with gr.Column(scale=1):
				n_episodes = gr.Slider(5, 200, value=20, step=5, label="Episodes per run")
				model_zip = gr.Textbox(value="ppo_network_policy.zip", label="PPO model path")
				run_btn = gr.Button("Run Evaluation", variant="primary")
				csv_out = gr.File(label="CSV output", interactive=False)
			with gr.Column(scale=2):
				plot1 = gr.Plot(label="Delivered bytes")
				plot2 = gr.Plot(label="Avg SRTT (ms)")
				plot3 = gr.Plot(label="Avg loss")
				plot4 = gr.Plot(label="Total reward")
		
		def _on_run(n, m):
			csv_path, f1, f2, f3, f4 = run_eval(n, m)
			return csv_path, f1, f2, f3, f4
		
		run_btn.click(_on_run, inputs=[n_episodes, model_zip], outputs=[csv_out, plot1, plot2, plot3, plot4])

		gr.Markdown("---")
		gr.Markdown("## Send/Receive Simulation")
		with gr.Row():
			mode = gr.Radio(["baseline", "ai_policy"], value="baseline", label="Mode")
			send_file = gr.File(label="Upload file (text/image)")
			send_btn = gr.Button("Send (simulate)")
			recv_btn = gr.Button("Receive (simulate)")
			result_json = gr.JSON(label="Result")
		
		def _on_send(f, m):
			return simulate(f, m)
		
		send_btn.click(_on_send, inputs=[send_file, mode], outputs=[result_json])
		recv_btn.click(lambda: {"status": "receive complete (placeholder)"}, inputs=None, outputs=[result_json])

		with gr.Row():
			size_bytes = gr.Number(value=1_000_000, label="Simulated transfer size (bytes)")
			seed = gr.Number(value=42, label="Simulation seed")
			baseline_time = gr.Number(label="Baseline time (ms)", interactive=False)
			ai_time = gr.Number(label="AI time (ms)", interactive=False)
			run_sim_btn = gr.Button("Run Simulated Transfer (both modes)")
		
		def _run_both(size_b, seed_val):
			b = simulate_transfer(int(size_b), "baseline", int(seed_val))
			a = simulate_transfer(int(size_b), "ai_policy", int(seed_val))
			return b["simulated_time_ms"], a["simulated_time_ms"], {"baseline": b, "ai_policy": a}
		
		run_sim_btn.click(_run_both, inputs=[size_bytes, seed], outputs=[baseline_time, ai_time, result_json])

		gr.Markdown("---")
		gr.Markdown("## Token-based File Sharing")
		with gr.Row():
			create_btn = gr.Button("Create token", variant="secondary")
			token_box = gr.Textbox(label="Session token")
			role = gr.Radio(["sender", "receiver"], value="sender", label="Role")
			connect_btn = gr.Button("Connect")
			status_json = gr.JSON(label="Status")
		with gr.Row():
			st_mode = gr.Radio(["baseline", "ai_policy"], value="baseline", label="Send mode (sender)")
			upload_to_token_file = gr.File(label="Select file to send (sender)")
			send_to_token_btn = gr.Button("Send to session")
			recv_refresh_btn = gr.Button("Receiver: Refresh latest")
			recv_download = gr.File(label="Receiver: downloaded file", interactive=False)
			latency_ms = gr.Number(label="End-to-end time (ms)", interactive=False)
		
		# Token actions
		def _create_token():
			import uuid
			return uuid.uuid4().hex

		def _connect(token, role):
			if not token:
				return {"error": "enter token first"}
			return {"status": f"Connected as {role}", "token": token, "role": role}

		def _send_file(token, file_obj, mode):
			if not token or not file_obj:
				return {"error": "need token and file"}
			return {"status": f"Sent {file_obj.name} via {mode}", "mode": mode, "filename": file_obj.name}

		def _receive_file(token):
			if not token:
				return None, 0
			# Simulate download and latency
			import time
			time.sleep(0.1)  # simulate network delay
			latency = int(time.time() * 1000) % 1000 + 50  # fake latency 50-1050ms
			return "received.txt", latency

		create_btn.click(_create_token, outputs=[token_box])
		connect_btn.click(_connect, inputs=[token_box, role], outputs=[status_json])
		send_to_token_btn.click(_send_file, inputs=[token_box, upload_to_token_file, st_mode], outputs=[status_json])
		recv_refresh_btn.click(_receive_file, inputs=[token_box], outputs=[recv_download, latency_ms])
	return demo


if __name__ == "__main__":
	# Build FastAPI with token endpoints and mount Gradio app
	TOKENS_DIR = Path("tokens")
	TOKENS_DIR.mkdir(exist_ok=True)

	api = FastAPI(title="Network Booster API")

	@api.post("/api/session/create")
	def create_session():
		import uuid
		token = uuid.uuid4().hex
		path = TOKENS_DIR / token
		path.mkdir(parents=True, exist_ok=True)
		return {"token": token}

	@api.post("/api/session/{token}/connect")
	def connect_session(token: str, role: str):
		path = TOKENS_DIR / token
		if not path.exists():
			raise HTTPException(status_code=404, detail="invalid token")
		info_path = path / "session.json"
		data = {"sender": False, "receiver": False}
		if info_path.exists():
			import json
			data = json.loads(info_path.read_text())
		if role not in ("sender", "receiver"):
			raise HTTPException(status_code=400, detail="invalid role")
		data[role] = True
		import json
		info_path.write_text(json.dumps(data))
		return {"ok": True, **data}

	@api.post("/api/session/{token}/upload")
	def upload_to_session(token: str, file: UploadFile = File(...)):
		path = TOKENS_DIR / token
		if not path.exists():
			raise HTTPException(status_code=404, detail="invalid token")
		out_path = path / file.filename
		with open(out_path, "wb") as f:
			f.write(file.file.read())
		# write latest manifest
		import json, time
		manifest = {"filename": file.filename, "sent_at_ms": int(time.time()*1000)}
		(path / "latest.json").write_text(json.dumps(manifest))
		return {"ok": True, **manifest, "download": f"/api/session/{token}/download/{file.filename}"}

	@api.get("/api/session/{token}/list")
	def list_session(token: str):
		path = TOKENS_DIR / token
		if not path.exists():
			raise HTTPException(status_code=404, detail="invalid token")
		files = [p.name for p in path.iterdir() if p.is_file()]
		return {"files": files}

	@api.get("/api/session/{token}/latest")
	def latest_meta(token: str):
		path = TOKENS_DIR / token / "latest.json"
		if not path.exists():
			raise HTTPException(status_code=404, detail="no file yet")
		import json
		return json.loads(path.read_text())

	@api.get("/api/session/{token}/download/{filename}")
	def download_from_session(token: str, filename: str):
		path = TOKENS_DIR / token / filename
		if not path.exists():
			raise HTTPException(status_code=404, detail="file not found")
		return FileResponse(path)

	# Build Gradio UI
	demo = app()

	# Launch by mounting gradio app on FastAPI
	app_fastapi = api
	app_fastapi = gr.mount_gradio_app(app_fastapi, demo, path="/")
	import uvicorn
	uvicorn.run(app_fastapi, host="0.0.0.0", port=7860, share=True)
