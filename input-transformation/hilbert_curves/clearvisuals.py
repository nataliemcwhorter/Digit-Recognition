from pathlib import Path

# 1. Specify the target directory
folder_path = Path("../")

# 2. Define image extensions to target (case-insensitive check below)
photo_extensions = {".jpg", ".jpeg", ".png"}

# 3 & 4. Loop through items and delete matching image files
for i in range(1,10):
    name = 0.1 * i
    out_dir = Path(f"../{name:.1f}")
    for file_path in out_dir.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in photo_extensions:
            # Uncomment the line below to test before deleting:
            print(f"Would delete: {file_path.name}")

            file_path.unlink()
            print(f"Deleted: {file_path.name}")
