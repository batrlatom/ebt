from __future__ import annotations

from dataclasses import asdict
import json
from typing import List

from src.project.config import ExperimentConfig, build_arg_parser, config_from_dict, load_config
from src.project.eval import evaluate_from_checkpoint
from src.project.inference import run_batched_inference
from src.project.sanity import run_sanity
from src.project.train import train
from src.project.utils.checkpoint import load_checkpoint


def _split_prompts(prompt: str) -> List[str]:
    if "||" in prompt:
        return [p.strip() for p in prompt.split("||") if p.strip()]
    return [prompt]


def _load_checkpoint_config(checkpoint_path: str) -> ExperimentConfig:
    ckpt = load_checkpoint(checkpoint_path, map_location="cpu")
    return config_from_dict(ckpt["config"])


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.mode in {"eval", "infer"} and args.checkpoint == "":
        raise ValueError("--checkpoint is required for eval/infer")

    if args.mode in {"eval", "infer"} and args.config is None:
        config = _load_checkpoint_config(args.checkpoint)
    else:
        config = load_config(args.config, args.override, preset=args.preset)

    if args.mode == "train":
        stats = train(config)
        print(json.dumps({"mode": "train", "stats": stats}, indent=2))
        return

    if args.mode == "eval":
        stats = evaluate_from_checkpoint(config, args.checkpoint)
        print(json.dumps({"mode": "eval", "stats": stats}, indent=2))
        return

    if args.mode == "infer":
        prompts = _split_prompts(args.prompt)
        outputs = run_batched_inference(
            checkpoint_path=args.checkpoint,
            prompts=prompts,
            device=config.train.device,
            max_gen_len=config.inference.infer_max_gen_len,
            num_samples=args.num_samples,
        )
        print(json.dumps({"mode": "infer", "outputs": outputs}, indent=2, ensure_ascii=False))
        return

    if args.mode == "sanity":
        config.data.synthetic_fallback = True
        config.train.dry_run = True
        stats = run_sanity(config)
        print(json.dumps({"mode": "sanity", "stats": stats}, indent=2))
        return


if __name__ == "__main__":
    main()
