# Source - https://stackoverflow.com/a/56933928
# Posted by Prateek Dhanuka, modified by community. See post 'Timeline' for change history
# Retrieved 2026-12-03, License - CC BY-SA 4.0

import numpy as np
from PIL import Image
from pathlib import Path
import cv2
import os

def batch_convert_to_bw(input_folder: str, output_folder: str = None, threshold: bool = False):
    """Converts all PNG images in a folder to black and white and drops iCCP metadata.

    Args:
        input_folder: Path to the folder containing original PNGs.
        output_folder: Path to save processed images (overwrites originals if
          None).
        threshold: If True, converts to strict 1-bit black/white (no gray).
          If False, converts to 8-bit grayscale.
    """
    in_path = Path(input_folder)
    out_path = Path(output_folder) if output_folder else in_path
    out_path.mkdir(parents=True, exist_ok=True)

    # '1' = pure 1-bit black & white; 'L' = 8-bit grayscale
    mode = "1" if threshold else "L"

    for file_path in in_path.glob("*.png"):
        with Image.open(file_path) as img:
            # Convert image to black & white / grayscale
            bw_img = img.convert(mode)

            # Save without the broken icc_profile chunk
            save_location = out_path / file_path.name
            bw_img.save(save_location, format="PNG", icc_profile=None)


IMG_DIR = '../monochromatic'
batch_convert_to_bw("separated-figures", "monochromatic", threshold=False)
print(os.listdir(IMG_DIR))
for img in os.listdir(IMG_DIR):
    img_array = cv2.imread(os.path.join(IMG_DIR,img), cv2.IMREAD_GRAYSCALE)
    img_pil = Image.fromarray(img_array)
    img_28x28 = np.array(img_pil.resize((28,28)))
    img_array = (img_28x28.flatten())
    img_array  = img_array.reshape(-1,1).T
    print(img_array)
    print(len(img_array[0]))
    data = np.array(img_array)
    with open('../output.csv', 'ab') as f:
        np.savetxt(f, data, delimiter=',', fmt='%d')