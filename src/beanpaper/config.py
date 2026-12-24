"""Class metadata for the bean and gourd dataset (Mendeley 10.17632/w63d7xnrj5.1).

Folder names are kept exactly as in the dataset. ``PLANT_PART`` records which
organ each class shows; entries marked ``verify`` should be confirmed from the
contact sheets produced by the audit notebook before they go into the paper.
"""

CLASSES = [
    "Bacterial_Pathogen",
    "Bean_Halo_Blight",
    "Bean_Healthy",
    "Bean_No_Disease",
    "Bean_Yellow_Mosaic",
    "Gourd_Blossom_Rot",
    "Gourd_Downy_Mildew",
    "Gourd_Gray_Mold",
    "Gourd_Healthy",
    "Gourd_Healthy_Leaf",
]

CROP = {c: ("Gourd" if c.startswith("Gourd") else "Bean") for c in CLASSES}

CONDITION = {
    "Bacterial_Pathogen": "Disease",
    "Bean_Halo_Blight": "Disease",
    "Bean_Healthy": "Healthy",
    "Bean_No_Disease": "Healthy",
    "Bean_Yellow_Mosaic": "Disease",
    "Gourd_Blossom_Rot": "Disease",
    "Gourd_Downy_Mildew": "Disease",
    "Gourd_Gray_Mold": "Disease",
    "Gourd_Healthy": "Healthy",
    "Gourd_Healthy_Leaf": "Healthy",
}

# Checked on the audit contact sheets; Gray Mold = leaf and Blossom Rot = fruit confirmed by the author (12-22).
PLANT_PART = {
    "Bacterial_Pathogen": "Pod",
    "Bean_Halo_Blight": "Leaf",
    "Bean_Healthy": "Leaf",
    "Bean_No_Disease": "Pod",
    "Bean_Yellow_Mosaic": "Leaf",
    "Gourd_Blossom_Rot": "Fruit",
    "Gourd_Downy_Mildew": "Leaf",
    "Gourd_Gray_Mold": "Leaf",
    "Gourd_Healthy": "Fruit",
    "Gourd_Healthy_Leaf": "Leaf",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Names shown in the paper, final figures, tables and the web app. Internal labels (folder names, manifests,
# checkpoints, result CSVs) stay as in the dataset, so no retraining or re-run is needed. The author renamed
# Bacterial_Pathogen to show that it is a bean (hyacinth bean, Lablab purpureus) class like the others.
DISPLAY_NAMES = {c: c for c in CLASSES} | {"Bacterial_Pathogen": "Bean_Bacterial_Pathogen"}


def display_name(label: str, spaces: bool = False) -> str:
    """Paper / figure / web-app name of an internal class label."""
    name = DISPLAY_NAMES.get(label, label)
    return name.replace("_", " ") if spaces else name
