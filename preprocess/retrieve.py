import multiprocessing as mp
from pathlib import Path
import yaml
import json
import os
import argparse
from loguru import logger
import threading
import torch
from tqdm import tqdm
import time
from model.retriever import build_retriever

def load_existing_results(output_file):
    # Load existing results from the specified file

    existing_q_ids = set()
    if os.path.exists(output_file):

        with open(output_file, "r") as f:
            existing_results = [json.loads(line) for line in f]
        
        for result in existing_results:
            existing_q_ids.add(result['q_id'])

        return existing_q_ids

    return existing_q_ids


def save_results_thread(result_queue, output_file, lock, total_samples):
    # Save results to the specified file in a separate thread

    pbar = tqdm(total=total_samples, desc="Saving results", leave=False)

    while True:
        try:
            result = result_queue.get(timeout=1)
            if result is None:
                break

            with lock:
                with open(output_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")

            pbar.update(1)
            pbar.set_postfix({"q_id": result.get('q_id', 'unknown')})
        except:
            continue

    pbar.close()


def worker_process_retrieval(worker_id, data_queue, result_queue, cfg, device_id):
    # Worker process to retrieve results

    torch.cuda.set_device(device_id)
    device = f"cuda:{device_id}"
    device_obj = torch.device(device)

    logger.info(f"Worker {worker_id} started on device {device}")

    retriever = build_retriever(cfg['dataset']['retrieval']['model'], device)
    embedding_output_path = Path(cfg['dataset']['retrieval']['image_embedding_dir'])

    while True:
        try:
            sample = data_queue.get(timeout=1)
            if sample is None:
                break

            question = sample['question']
            doc_id = sample['doc_id']

            queries = [question]

            doc_dir = embedding_output_path / doc_id
            embedding_file = doc_dir / "embedding.pt"
            metadata_file = doc_dir / "metadata.json"
            if not embedding_file.exists() or not metadata_file.exists():
                logger.error(f"Embedding file or metadata file not found for doc_id: {doc_id}")
                continue

            start_time = time.time()
            image_embeddings = torch.load(embedding_file, map_location=device_obj).to(device)

            query_embeddings = retriever.encode_queries(queries)

            score = retriever.compute_score(query_embeddings, image_embeddings)

            end_time = time.time()
            latency = round(end_time - start_time, 2)

            scores = score.cpu().numpy().flatten()
            sorted_indices = scores.argsort()[::-1]
            page_rank = (sorted_indices + 1).tolist()
            sorted_scores = scores[sorted_indices].tolist()

            sample['page_rank'] = page_rank
            sample['sorted_scores'] = sorted_scores
            sample['latency'] = latency
            result_queue.put(sample)

            torch.cuda.empty_cache()
        except Exception as e:
            logger.error(f"Worker {worker_id} error processing sample: {e}")
            continue


def process_retrieval(args):
    with open(args.yaml_file, "r") as f:
        cfg = yaml.safe_load(f)

    output_file = cfg['dataset']['retrieval']['output_file']
    data_file = cfg['dataset']['data']['normalized_file']

    exsiting_question_ids = load_existing_results(output_file)

    with open(data_file, "r") as f:
        data = json.load(f)

    if not data:
        logger.error("No data found in the specified file.")
        return

    samples = []
    total_samples = 0
    skipped_samples = 0

    for sample in data:
        total_samples += 1
        q_id = sample['q_id']

        if q_id in exsiting_question_ids:
            skipped_samples += 1
            continue

        samples.append(sample)

    logger.info(f"Total samples: {total_samples}, Skipped samples: {skipped_samples}, Samples to process: {len(samples)}")

    if not samples:
        logger.warning("All samples already processed. No new samples to process.")
        return

    num_workers = args.num_workers
    num_gpus = torch.cuda.device_count()

    if num_gpus == 0:
        logger.error("No GPUs found. Exiting.")
        return

    data_queue = mp.Queue()
    result_queue = mp.Queue()

    for sample in samples:
        data_queue.put(sample)

    for _ in range(num_workers):
        data_queue.put(None)

    save_lock = threading.Lock()
    save_thread = threading.Thread(
        target=save_results_thread, 
        args=(result_queue, output_file, save_lock, len(samples))
    )
    save_thread.daemon = True
    save_thread.start()

    processes = []

    for i in range(num_workers):
        device_id = i % num_gpus  # Distribute workers across available GPUs
        p = mp.Process(
            target=worker_process_retrieval,
            args=(i, data_queue, result_queue, cfg, device_id)
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    result_queue.put(None)
    save_thread.join()

    logger.info(f"Processing completed. Results saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Retrieve with Multiprocessing")
    parser.add_argument("--yaml_file", type=str, required=True, help="Path to the YAML file.")
    parser.add_argument("--device", type=str, default="cuda", help="Device to run the model on (e.g., 'cuda').")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of worker processes to use for parallel processing.")

    args = parser.parse_args()

    if mp.get_start_method(allow_none=True) is None:
        mp.set_start_method("spawn")

    process_retrieval(args)

if __name__ == "__main__":
    logger.opt(colors=True).info(
        "<bold><cyan>"
        "   🚀  STARTING  RETRIEVAL  PROCESS"
        "</cyan></bold>"
    )

    main()