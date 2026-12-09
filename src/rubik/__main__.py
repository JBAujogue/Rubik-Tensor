from fire import Fire


def interface():
    from rubik.interface.app import app

    return app


def train(config: str):
    from rubik.train.sft.train import run_sft

    return run_sft(config)


def eval(config: str):
    from rubik.train.sft.eval import run_eval

    return run_eval(config)


if __name__ == "__main__":
    Fire({"interface": interface, "train": train, "eval": eval})
