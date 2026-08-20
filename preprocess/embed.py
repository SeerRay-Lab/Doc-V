import argparse
from loguru import logger
from pathlib import Path
import yaml
import json
import torch
import time
from tqdm import tqdm
import multiprocessing as mp
import threading
from model.retriever import build_retriever
from preprocess.utils import load_image


def load_existing_embeddings(embedding_output_path):
    """Load existing image embeddings from the specified output path."""
    embedding_output_path = Path(embedding_output_path)
    doc_ids = []

    for item in embedding_output_path.iterdir():
        if item.is_dir():
            metadata_file = item / "metadata.json"
            embedding_file = item / "embedding.pt"
            if metadata_file.exists() and embedding_file.exists():
                doc_ids.append(item.name)

    return doc_ids

def worker_process(
    worker_id,
    data_queue,
    args,
    cfg,
    device_id,
    progress_counter
):
    torch.cuda.set_device(device_id)
    device = f"cuda:{device_id}"

    logger.info(f"Worker {worker_id} starting on device {device}")

    retriever = build_retriever(cfg['dataset']['retrieval']['model'], device)

    while True:
        sample = data_queue.get(timeout=1)
        if sample is None:
            break

        doc_id, output_path = sample

        image_path = Path(cfg['dataset']['images']['image_root'])
        image_type = cfg['dataset']['images']['image_type']

        doc_output_dir = Path(output_path, doc_id)
        doc_output_dir.mkdir(parents=True, exist_ok=True)

        image_pattern = f'{doc_id}_*.{image_type}'
        image_files = list(image_path.glob(image_pattern))

        def extract_page_number(filepath):
            filename = filepath.stem
            return int(filename.split('_')[-1])
            
        sorted_images = sorted(image_files, key=extract_page_number)

        all_images = [load_image(img) for img in sorted_images]
        logger.info(f"Processing {doc_id} with {len(all_images)} images")

        start_time = time.time()
        batch_size = args.batch_size

        image_embeddings = retriever.encode_images(all_images, batch_size=batch_size)

        torch.save(image_embeddings, doc_output_dir / "embedding.pt")
        end_time = time.time()
        latency = round(end_time - start_time, 2)
        logger.info(f"Processed {doc_id} in {latency} seconds")

        metadata = {
            "doc_id": doc_id,
            "num_images": len(all_images),
            "images": [str(img) for img in sorted_images],
            "latency": latency
        }

        with open(doc_output_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        with progress_counter.get_lock():
            progress_counter.value += 1


def embed_dataset(args):
    """Embed images from the dataset using the specified model and output path."""
    with open(args.yaml_file, 'r') as f:
        cfg = yaml.safe_load(f)

    embedding_output_path = Path(cfg['dataset']['retrieval']['image_embedding_dir'])
    data_file = cfg['dataset']['data']['normalized_file']
    embedding_output_path.mkdir(parents=True, exist_ok=True)

    existing_doc_ids = load_existing_embeddings(embedding_output_path)

    with open(data_file, 'r') as f:
        if data_file.endswith('.jsonl'):
            data = [json.loads(line) for line in f]
        else:
            data = json.load(f)

    if not data:
        logger.error("No data found in the specified file.")
        return

    samples = set()
    unique_doc_ids = set()
    total_samples = 0
    skipped_samples = 0

    for sample in data:
        total_samples += 1
        doc_id = sample['doc_id']
        unique_doc_ids.add(doc_id)

        if doc_id in existing_doc_ids:
            skipped_samples += 1
            continue

        samples.add((doc_id, embedding_output_path))

    logger.info(f"Total samples: {total_samples}, Total unique document: {len(unique_doc_ids)}, Skipped document: {skipped_samples}, Documents to process: {len(samples)}")

    if not samples:
        logger.warning("All samples already processed. No new samples to process.")
        return
    
    num_workers = args.num_workers
    num_gpus = torch.cuda.device_count()

    if num_gpus == 0:
        logger.warning("No GPUs found.")
        return
    
    logger.info(f"Using {num_workers} workers across {num_gpus} GPUs.")

    # Create queues
    data_queue = mp.Queue()

    # Add samples to data queue
    for sample in samples:
        data_queue.put(sample)

    # Add sentinel values to stop workers
    for _ in range(num_workers):
        data_queue.put(None)

    progress_counter = mp.Value('i', 0)
    total_to_process = len(samples)

    def progress_monitor():
        with tqdm(total=total_to_process, desc="Total Progress") as pbar:
            last = 0
            while True:
                time.sleep(0.5)
                current = progress_counter.value
                delta = current - last
                if delta > 0:
                    pbar.update(delta)
                    last = current
                if current >= total_to_process:
                    break

    monitor_thread = threading.Thread(target=progress_monitor, daemon=True)
    monitor_thread.start()

    # Start worker processes
    processes = []
    for i in range(num_workers):
        device_id = i % num_gpus  # Distribute workers across available GPUs
        p = mp.Process(
            target=worker_process,
            args=(i, data_queue, args, cfg, device_id, progress_counter)
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    logger.info(f"Embedding completed.")


def main():
    parser = argparse.ArgumentParser(description='Image Embedding')
    parser.add_argument('--yaml_file', type=str, required=True)
    parser.add_argument('--devices', type=str, default='cuda', help='Device to run the model on (e.g., cuda).')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for embedding.')
    parser.add_argument('--num_workers', type=int, default=1, help='Number of worker processes for embedding.')

    args = parser.parse_args()

    logger.info(f"Embedding images using {args.devices} with {args.num_workers} workers.")

    if mp.get_start_method(allow_none=True) is None:
        mp.set_start_method('spawn')

    embed_dataset(args)


if __name__ == '__main__':
    logger.opt(colors=True).info(
        "<bold><cyan>"
        "   🚀  STARTING  IMAGE  EMBEDDING  PROCESS"
        "</cyan></bold>"
    )
    main()

