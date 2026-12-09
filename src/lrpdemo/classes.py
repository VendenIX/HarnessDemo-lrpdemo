"""The 10 Imagenette classes: wnids in ImageFolder (sorted) order and their ImageNet-1k indices."""

IMAGENETTE_WNIDS: tuple[str, ...] = (
    "n01440764",
    "n02102040",
    "n02979186",
    "n03000684",
    "n03028079",
    "n03394916",
    "n03417042",
    "n03425413",
    "n03445777",
    "n03888257",
)

IMAGENETTE_NAMES: tuple[str, ...] = (
    "tench",
    "English springer",
    "cassette player",
    "chain saw",
    "church",
    "French horn",
    "garbage truck",
    "gas pump",
    "golf ball",
    "parachute",
)

# Index into the 1000 ImageNet-1k logits for each class above, same order.
IMAGENET_INDICES: tuple[int, ...] = (0, 217, 482, 491, 497, 566, 569, 571, 574, 701)
