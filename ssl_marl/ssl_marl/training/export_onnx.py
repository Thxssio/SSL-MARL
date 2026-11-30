"""Export the deterministic actor (with observation normalisation baked in) to ONNX,
e.g. to run it inside a ROS2 node of the TAURA framework (onnxruntime).

    python -m ssl_marl.training.export_onnx runs/go_to_ball/best.pt go_to_ball.onnx

Input  'obs'    : float32 [batch, obs_dim]  (same layout as SSLBaseEnv._observe)
Output 'action' : float32 [batch, act_dim]  in [-1, 1] -> scale like SSLBaseEnv._action_to_command
"""
import argparse
import json

import torch

from ssl_marl.training.ppo import load_model


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("output")
    args = p.parse_args(argv)
    model, meta = load_model(args.checkpoint)
    model.eval()
    dummy = torch.zeros(1, model.obs_dim)
    torch.onnx.export(model, dummy, args.output, input_names=["obs"], output_names=["action"],
                      dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}}, opset_version=17)
    with open(args.output + ".json", "w") as f:
        json.dump({"obs_dim": model.obs_dim, "act_dim": model.act_dim, **meta}, f, indent=2)
    print(f"exported {args.output} (+ .json metadata)")


if __name__ == "__main__":
    main()
