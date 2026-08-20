import math
from io import BytesIO
import base64
from PIL import Image
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from loguru import logger
import argparse
import yaml

def load_dataset_config(yaml_file: str):
    """Load dataset configuration from a YAML file."""
    with open(yaml_file, 'r') as f:
        cfg = yaml.safe_load(f)

    og_image_dir = cfg['dataset']['images']['image_root']
    resized_image_dir = cfg['dataset']['images']['resized_image_root']
    resized_image_size = cfg['dataset']['images']['resized_image_size']
    image_type = cfg['dataset']['images']['image_type']
    
    Path(resized_image_dir).mkdir(parents=True, exist_ok=True)
    return {
        "og_image_dir": og_image_dir,
        "resized_image_dir": resized_image_dir,
        "resized_pixels": resized_image_size * 28 * 28,
        "image_type": image_type,
        "cfg": cfg,
    }


def process_image(
    image,
    resized_pixels: int = 28 * 28 * 1024,
):
    """
    Resize an image to a specified size.
    """
    if isinstance(image, str):
        image = Image.open(image).convert("RGB")
    elif isinstance(image, dict):
        img_data = image['bytes']
        if isinstance(img_data, str):
            img_data = base64.b64decode(img_data)
        image = Image.open(BytesIO(img_data))

    # Resize down if too large
    if (image.width * image.height) != resized_pixels:
        resize_factor = math.sqrt(resized_pixels / (image.width * image.height))
        w, h = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((w, h), resample=Image.Resampling.NEAREST)

    # ensure RGB
    if image.mode != "RGB":
        image = image.convert("RGB")

    return image


def process_and_save(img_path: str, output_dir: str, resized_pixels: int):
    """
    Process and save an image.
    """
    try:
        processed = process_image(image=str(img_path), resized_pixels=resized_pixels)
        save_path = output_dir / img_path.name
        processed.save(save_path, format="JPEG")
        return True, img_path.name
    except Exception as e:
        return False, f"{img_path.name}: {e}"


def batch_process_images(yaml_file: str, num_workers: int):
    """
    Parallel processing of images in a folder using ThreadPoolExecutor.
    """

    params = load_dataset_config(yaml_file)
    input_dir = Path(params["og_image_dir"])
    output_dir = Path(params["resized_image_dir"])
    resized_pixels = params["resized_pixels"]
    image_type = params["image_type"]

    images = list(input_dir.glob(f"*.{image_type}"))

    logger.info(f"Found {len(images)} images in {input_dir}. Using {num_workers} threads.")

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(process_and_save, img, output_dir, resized_pixels) for img in images]

        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
            success, msg = future.result()
            if not success:
                tqdm.write(f"❌ {msg}")


def main():
    parser = argparse.ArgumentParser(description="Resize images in a folder.")
    parser.add_argument('--yaml_file', type=str, required=True)
    parser.add_argument("--num_workers", type=int, default=8, help="Number of worker threads.")
    args = parser.parse_args()
    batch_process_images(args.yaml_file, args.num_workers)



if __name__ == "__main__":
    logger.opt(colors=True).info(
        "<bold><cyan>"
        "   🚀  STARTING  IMAGE  RESIZING"
        "</cyan></bold>"
    )
    main()