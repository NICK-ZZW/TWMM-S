from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parents[3] / "data" / "pictures"
CT_EXT = ".tif"
PHOTO_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
CT_UM_PER_PX = 42.0
PHOTO_ROCK_CENTER_RATIO = 1.0
PHOTO_ROCK_GRABCUT_ITERS = 5
PHOTO_ROCK_CLOSE_KSIZE = 5
PHOTO_ROCK_FALLBACK_THRESH = 10
