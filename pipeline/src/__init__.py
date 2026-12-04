"""BongoScan AI: reproducible Bengali document-layout robustness toolkit."""

CLASS_NAMES = ("text-box", "paragraph", "image", "table")
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}
PROJECT_VERSION = "2.2.0"
