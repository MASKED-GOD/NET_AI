import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
	sys.path.insert(0, ROOT)

from train.evaluate_baseline_vs_ai import evaluate
from train.inference_example import PolicyRunner


st.set_page_config(page_title="Network Booster UI", layout="wide")
st.title("Network Booster: Baseline vs AI")

with st.sidebar:
	st.header("Controls")
	n_episodes = st.number_input("Episodes per run", min_value=5, max_value=200, value=20, step=5)
	model_zip = st.text_input("PPO model path", value="ppo_network_policy.zip")
	if st.button("Run Evaluation"):
		with st.spinner("Running episodes and generating comparison..."):
			paths = evaluate(n_episodes=int(n_episodes), model_zip=model_zip, out_prefix="results_ui")
			st.session_state["results_paths"] = paths

	st.divider()
	st.header("Send/Receive Test")
	col_mode = st.radio("Mode", ["baseline", "ai_policy"], horizontal=True)
	uploaded = st.file_uploader("Upload text/image file to simulate send", type=["txt", "png", "jpg", "jpeg"])
	send_clicked = st.button("Send (simulate)")
	recv_clicked = st.button("Receive (simulate)")


def simulate_send_receive(data_bytes: bytes, use_ai: bool) -> dict:
	# This is a placeholder: in real deployment you would integrate with your transport.
	# We mimic an effect by running the ONNX policy once to produce an action and report it.
	res = {"size_bytes": len(data_bytes)}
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


tab_results, tab_live = st.tabs(["Comparison Charts", "Send/Receive Live Test"])

with tab_results:
	st.subheader("Comparison Charts")
	paths = st.session_state.get("results_paths")
	if paths and os.path.exists(paths["csv"]):
		df = pd.read_csv(paths["csv"]) 
		c1, c2 = st.columns(2)
		with c1:
			st.caption("Delivered bytes per episode")
			st.bar_chart(df.pivot(index="episode", columns="variant", values="delivered_sum_bytes"))
		with c2:
			st.caption("Average SRTT (ms) per episode")
			st.line_chart(df.pivot(index="episode", columns="variant", values="avg_srtt_ms"))
		c3, c4 = st.columns(2)
		with c3:
			st.caption("Average loss per episode")
			st.line_chart(df.pivot(index="episode", columns="variant", values="avg_loss"))
		with c4:
			st.caption("Total reward per episode")
			st.line_chart(df.pivot(index="episode", columns="variant", values="total_reward"))
		st.download_button("Download CSV", data=df.to_csv(index=False), file_name="results_ui.csv", mime="text/csv")
		if os.path.exists(paths["xlsx"]):
			with open(paths["xlsx"], "rb") as f:
				st.download_button("Download Excel", data=f, file_name="results_ui.xlsx")
	else:
		st.info("Click 'Run Evaluation' in the sidebar to generate results.")

with tab_live:
	st.subheader("Send/Receive Simulation")
	if send_clicked and uploaded is not None:
		data = uploaded.read()
		res = simulate_send_receive(data, use_ai=(col_mode == "ai_policy"))
		st.json(res)
	if recv_clicked:
		st.write("Receive simulation complete (placeholder). Integrate with transport to fetch real stats.")

st.caption("Tip: To serve on a LAN/WAN server, run: streamlit run app.py --server.address 0.0.0.0 --server.port 8501")


