from fire import Fire


if __name__ == "__main__":
    from rubik.train.sft.eval import run_eval
    from rubik.train.sft.train import run_sft

    Fire({"sft": run_sft, "eval": run_eval})
