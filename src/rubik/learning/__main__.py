from fire import Fire


if __name__ == "__main__":
    from rubik.learning.sft.eval import run_eval
    from rubik.learning.sft.train import run_sft

    Fire({"sft": run_sft, "eval": run_eval})
