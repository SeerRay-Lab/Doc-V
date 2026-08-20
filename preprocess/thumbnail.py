import argparse
from pathlib import Path
from PIL import Image, ImageFile, ImageFont, ImageOps, ImageDraw
import math
import yaml
import json
from loguru import logger
from tqdm import tqdm
import queue
import threading


ImageFile.LOAD_TRUNCATED_IMAGES = True

# Allow loading of arbitrarily large images
Image.MAX_IMAGE_PIXELS = None

def create_thumbnail_grids(
    image_files,
    per_page_size=256,
    border=3,
    margin=20,
    max_pages=108,
    max_grid_dim=6
):
    """
    Automatically generate thumbnail grids based on the number of pages;
    Each page can have up to max_grid_dim x max_grid_dim (default 6x6 = 36 pages);
    Up to 3 grids will be generated (processing the first 108 pages).
    The top of each page is tightly aligned with a black frame, and the image is scaled proportionally to a 256x256 area and centered.
    """

    if not image_files:
        return []

    if max_pages:
        image_files = image_files[:max_pages]
    total_pages = len(image_files)

    grids = []

    try:
        font = ImageFont.truetype("arial.ttf", 28)
    except:
        font = ImageFont.load_default()

    idx = 0

    dummy_draw = ImageDraw.Draw(Image.new("RGB", (100, 100)))
    dummy_bbox = dummy_draw.textbbox((0, 0), "Page 9999", font=font)
    text_h_ref = dummy_bbox[3] - dummy_bbox[1]
    text_gap = 7

    page_h = per_page_size + text_h_ref + text_gap
    page_w = per_page_size

    while idx < total_pages:
        batch = image_files[idx:idx + max_grid_dim * max_grid_dim]
        batch_size = len(batch)

        cols = min(max_grid_dim, math.ceil(math.sqrt(batch_size)))
        rows = min(max_grid_dim, math.ceil(batch_size / cols))

        grid_w = cols * page_w + (cols + 1) * margin
        grid_h = rows * page_h + (rows + 1) * margin

        grid_img = Image.new("RGB", (grid_w, grid_h), (255, 255, 255))
        draw = ImageDraw.Draw(grid_img)

        for i, img_path in enumerate(batch):
            page_global_idx = 1 + idx + i

            row = i // cols
            col = i % cols

            x0 = margin + col * (page_w + margin)
            y0 = margin + row * (page_h + margin)

            text = f"Page Index {page_global_idx}"
            bbox = draw.textbbox((0, 0), text, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]

            text_x = x0 + (page_w - text_w) // 2
            text_y = y0
            draw.text((text_x, text_y), text, fill="black", font=font)

            img = Image.open(img_path).convert("RGB")
            w, h = img.size
            ratio = min(per_page_size / w, per_page_size / h)
            new_w = int(w * ratio)
            new_h = int(h * ratio)

            img_resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            img_resized = ImageOps.expand(img_resized, border=border, fill="black")

            offset_x = (per_page_size - img_resized.width) // 2
            offset_y = (per_page_size - img_resized.height) // 2

            img_x = x0 + offset_x
            img_y = y0 + text_h + text_gap

            grid_img.paste(img_resized, (img_x, img_y))

        grids.append(grid_img)
        idx += max_grid_dim * max_grid_dim

    return grids

def load_existing_thumbnails(thumbnail_output_path):
    """
    Return a list of doc_ids that have already generated thumbnails.
    """
    thumbnail_output_path = Path(thumbnail_output_path)

    existing_doc_ids = set()
    for jpg_file in thumbnail_output_path.glob("*.jpg"):
        stem = jpg_file.stem
        if "_" in stem:
            doc_id = stem.rsplit("_", 1)[0]
            existing_doc_ids.add(doc_id)
        
    return existing_doc_ids


def worker_thread(data_queue, cfg, progress_counter, lock, pbar):
    while True:
        try:
            sample = data_queue.get(timeout=1)
        except queue.Empty:
            break
        if sample is None:
            break

        doc_id, output_path = sample
        image_root = cfg['dataset']['images']['image_root']
        image_type = cfg['dataset']['images']['image_type']

        image_root_path = Path(image_root)
        image_pattern = f'{doc_id}_*.{image_type}'
        image_files = list(image_root_path.glob(image_pattern))

        if not image_files:
            logger.warning(f"No image files found for doc_id: {doc_id}. The thumbnail will not be generated.")

        def extract_page_number(filepath):
            filename = filepath.stem
            page_num_str = filename.split('_')[-1]
            return int(page_num_str)

        sorted_images = sorted(image_files, key=extract_page_number)

        thumbnail_imgs = create_thumbnail_grids(
            image_files=sorted_images,
            per_page_size=cfg['dataset']['thumbnails']['page_size'],
            max_grid_dim=cfg['dataset']['thumbnails']['max_grid_dim'],
            max_pages=cfg['dataset']['thumbnails']['max_pages'],
            margin=cfg['dataset']['thumbnails']['margin'],
            border=cfg['dataset']['thumbnails']['border']
        )

        for i, img in enumerate(thumbnail_imgs):
            save_path = Path(output_path) / f"{doc_id}_{i}.jpg"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(save_path, "JPEG")

        with lock:
            progress_counter[0] += 1
            pbar.update(1)

        data_queue.task_done()


def process_thumbnails(args):
    with open(args.yaml_file, 'r') as f:
        cfg = yaml.safe_load(f)

    thumbnail_output_path = Path(cfg['dataset']['thumbnails']['thumbnail_root'])
    thumbnail_output_path.mkdir(parents=True, exist_ok=True)

    data_path = cfg['dataset']['data']['normalized_file']

    
    existing_doc_ids = load_existing_thumbnails(thumbnail_output_path)

    with open(data_path, 'r') as f:
        if data_path.endswith('.jsonl'):
            data = [json.loads(line) for line in f]
        else:
            data = json.load(f)


    if not data:
        logger.error(f"No data found in {data_path}")
        return

    samples = set()
    unique_doc_ids = set()
    total_samples = 0
    skipped_samples = 0

    for sample in tqdm(data):
        total_samples += 1
        doc_id = sample['doc_id']
        unique_doc_ids.add(doc_id)

        if doc_id in existing_doc_ids:
            skipped_samples += 1
            continue

        samples.add((doc_id, thumbnail_output_path))

    logger.info(f"Total samples: {total_samples}, Total unique document: {len(unique_doc_ids)}, Skipped document: {skipped_samples}, Documents to process: {len(samples)}")

    if not samples:
        logger.warning("All samples already processed. No new samples to process.")
        return

    data_queue = queue.Queue()
    for sample in samples:
        data_queue.put(sample)

    progress_counter = [0]
    lock = threading.Lock()

    with tqdm(total=len(samples), desc="Total Progress") as pbar:
        threads = []
        for i in range(args.num_workers):
            t = threading.Thread(
                target=worker_thread,
                args=(data_queue, cfg, progress_counter, lock, pbar),
                daemon=True
            )
            t.start()
            threads.append(t)

        for t in threads:
            t.join()

    logger.info("Thumbnail processing completed.")

def main():
    parser = argparse.ArgumentParser(description="Generate thumbnails for documents.")
    parser.add_argument("--yaml_file", type=str, required=True, help="Path to the YAML configuration file.")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of worker threads to use for processing.")
    args = parser.parse_args()

    process_thumbnails(args)

if __name__ == "__main__":
    logger.opt(colors=True).info(
        "<bold><cyan>"
        "   🚀  STARTING  THUMBNAIL  GENERATION"
        "</cyan></bold>"
    )
    main()


    



