import sys

from brain_tumor_vit.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))

