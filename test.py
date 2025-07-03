import sys

from brain_tumor_vit.cli import main


if __name__ == "__main__":
    args = sys.argv[1:] or ["--image", "data/Testing/pituitary/Te-pi_0018.jpg"]
    raise SystemExit(main(["predict", *args]))

