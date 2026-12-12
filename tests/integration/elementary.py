from pathlib import Path

from rubik.engine import Cube


def main(ref_path: str) -> None:
    """
    Run elementary moves on a cube and check the result is conform.
    """
    observed = ""
    for axis in list("XYZ"):
        cube = Cube(3)
        cube(f"{axis}0")
        observed += str(cube) + "\n\n"

    with open(Path(ref_path).resolve()) as f:
        expected = f.read()
    assert observed == expected, f"Observed:\n{observed}\n\nExpected:\n{expected}"
    return


if __name__ == "__main__":
    main(ref_path="tests/integration/data/elementary.txt")
