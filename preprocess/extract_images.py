import os
from pdf2image import convert_from_path
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from PIL import Image
from loguru import logger
from tqdm import tqdm
import yaml
import argparse


def load_dataset_config(yaml_file: str):
    """Load dataset configuration from a YAML file."""
    with open(yaml_file, 'r') as f:
        cfg = yaml.safe_load(f)

    pdf_dir = cfg['dataset']['data']['document_root']
    image_dir = cfg['dataset']['images']['image_root']
    dpi_resolution = cfg['dataset']['images']['dpi']
    save_type = cfg['dataset']['images']['image_type']

    Path(image_dir).mkdir(parents=True, exist_ok=True)

    return {
        "pdf_dir": pdf_dir,
        "image_dir": image_dir,
        "dpi_resolution": dpi_resolution,
        "save_type": save_type,
        "cfg": cfg,
    }


def extract_images(yaml_file: str):
    """Extract images from PDFs."""
    params = load_dataset_config(yaml_file)

    pdf_dir = params["pdf_dir"]
    image_dir = params["image_dir"]
    dpi_resolution = params["dpi_resolution"]
    save_type = params["save_type"]

    pdf_files = list(Path(pdf_dir).glob("*.pdf"))
    if not pdf_files:
        logger.warning(f"No PDFs found in {pdf_dir} for image extraction.")
        return

    logger.info(f"Starting image extraction from {len(pdf_files)} PDFs in {pdf_dir}.")

    for pdf_path in tqdm(pdf_files, desc="Extracting images", unit="PDF"):
        get_images_from_pdf(
            pdf_path,
            save_dir=image_dir,
            dpi_resolution=dpi_resolution,
            save_type=save_type
        )

    logger.info(f"Images extracted from {pdf_dir} and saved to {image_dir}")


def process_single_pdf(args):
    pdf_path, image_dir, dpi_resolution, save_type = args
    try:
        get_images_from_pdf(
            pdf_path,
            save_dir=image_dir,
            dpi_resolution=dpi_resolution,
            save_type=save_type
        )
        return pdf_path, True, None
    except Exception as e:
        return pdf_path, False, str(e)


def extract_images_parallel(yaml_file: str, num_workers: int):
    """Extract images from PDFs in parallel using multiple processes."""
    params = load_dataset_config(yaml_file)

    pdf_dir = params["pdf_dir"]
    image_dir = params["image_dir"]
    dpi_resolution = params["dpi_resolution"]
    save_type = params["save_type"]

    pdf_files = list(Path(pdf_dir).glob("*.pdf"))
    if not pdf_files:
        logger.warning(f"No PDFs found in {pdf_dir} for image extraction.")
        return

    logger.info(
        f"Starting PARALLEL image extraction from {len(pdf_files)} PDFs "
        f"with {num_workers} workers."
    )

    tasks = [
        (str(pdf_path), image_dir, dpi_resolution, save_type)
        for pdf_path in pdf_files
    ]

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(process_single_pdf, task)
            for task in tasks
        ]

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Extracting images (parallel)",
            unit="PDF"
        ):
            pdf_path, success, error = future.result()
            if not success:
                logger.error(f"[FAILED] {pdf_path}: {error}")

    logger.info("Parallel image extraction finished.")



def get_images_from_pdf(
    pdf_path: str,
    save_dir: str = None,
    dpi_resolution: int = 144,
    save_type: str = 'jpg'
):
    """Extract images from each page of a PDF and optionally save them to a directory.

    Args:
        pdf_path (str): Path to the PDF file.
        save_dir (str, optional): Directory where images will be saved. If None, images are not saved. Defaults to None.
        max_pages (int, optional): Maximum number of pages to process. If None, all pages are processed. Defaults to None.
        dpi_resolution (int, optional): Resolution for image extraction. Defaults to 144.
        save_type (str, optional): Image file type to save as ('png', 'jpg', etc.). Defaults to 'jpg'.
    """
    pdf_path_obj = Path(pdf_path)
    assert pdf_path_obj.exists(), f"PDF file {pdf_path} does not exist."

    out_images = []

    # Create save directory if saving images is enabled
    if save_dir:
        save_dir_path = Path(save_dir)
        save_dir_path.mkdir(exist_ok=True, parents=True)

    try:
        # Convert PDF to images using pdf2image
        images = convert_from_path(pdf_path, dpi=dpi_resolution)
        logger.info(f"PDF {pdf_path} has {len(images)} pages.")

        # # Skip PDF if all images already exist in the save directory
        # pattern = f"{pdf_path_obj.stem}_*.{save_type}"
        # existing_images = list(save_dir_path.glob(pattern))
        # if len(existing_images) == len(images):
        #     logger.warning(f"Skipping PDF {pdf_path} as all images already exist in {save_dir}.")
        #     return

        for page_index, image in enumerate(images):
            out_images.append(image)

            # Save image if save directory is specified
            if save_dir:
                save_page_path = save_dir_path / f"{pdf_path_obj.stem}_{page_index}.{save_type}"
                if not save_page_path.exists():
                    image.save(save_page_path)
                    logger.info(f"Saved page {page_index} as image at {save_page_path}")

    except Exception as e:
        logger.error(f"Error extracting images from PDF {pdf_path}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Extract images from PDFs.")
    parser.add_argument('--yaml_file', type=str, required=True)
    parser.add_argument('--parallel', action='store_true')
    parser.add_argument('--num_workers', type=int, default=4)
    args = parser.parse_args()

    logger.info(f"Extracting images from PDFs in {args.yaml_file} using {'parallel' if args.parallel else 'sequential'} processing.")
    if args.parallel:
        extract_images_parallel(args.yaml_file, args.num_workers)
    else:
        extract_images(args.yaml_file)



if __name__ == "__main__":
    logger.opt(colors=True).info(
        "<bold><cyan>"
        "   🚀  STARTING  IMAGE  EXTRACTION"
        "</cyan></bold>"
    )
    main()
