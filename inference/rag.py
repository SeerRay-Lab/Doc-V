import argparse
from concurrent.futures import thread
import multiprocessing as mp
import yaml
from loguru import logger
from pathlib import Path
import json
import os
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import torch
from model.generator import build_generator
from prompt.prompt import baseline_prompt
import re

def extract_answer(text: str) -> str:
    if not text or not isinstance(text, str):
        return ""

    pattern = re.compile(
        r"<answer>\s*([\s\S]*?)\s*</answer>",
        re.IGNORECASE
    )

    match = pattern.search(text)
    if match:
        return match.group(1).strip()

    return ""


def load_existing_results(result_file):
    """Load existing results"""
    existing_q_ids = set()
    if os.path.exists(result_file):
        with open(result_file, 'r') as f:
            for line in f:
                data = json.loads(line)
                existing_q_ids.add(data['q_id'])
    return existing_q_ids


def load_retrieved_data(retrieval_file):
    """Load retrieved data"""
    if not os.path.exists(retrieval_file):
        logger.error(f"Retrieval file not found: {retrieval_file}")
        raise FileNotFoundError(f"Retrieval file not found: {retrieval_file}")

    retrieved_data_dict = {}
    with open(retrieval_file, "r", encoding="utf-8") as f:
        if retrieval_file.endswith(".jsonl"):
            retrieved_data = [json.loads(line) for line in f]
        else:
            retrieved_data = json.load(f)
    
    for result in retrieved_data:
        retrieved_data_dict[result['q_id']] = result

    return retrieved_data_dict


def get_retrieval_image(retrieval_data_dict, image_root_dir, image_type, q_id, top_k):
    """Get retrieval top-k images"""
    images = []

    retrieved_data = retrieval_data_dict[q_id]
    page_rank = retrieved_data['page_rank'][:top_k]
    doc_id = retrieved_data['doc_id']

    for page_index in page_rank:
        page = page_index - 1
        images.append(f"{image_root_dir}/{doc_id}_{page}.{image_type}")

    return images


def process_sample(sample, processed_q_ids, cfg, retrieval_data_dict, k):
    """Process a single sample"""
    q_id = sample['q_id']

    if q_id in processed_q_ids:
        return None, "skipped"
    
    if q_id not in retrieval_data_dict:
        logger.error(f"Question ID {q_id} not found in retrieved data.")
        return None, "error"
    
    images = get_retrieval_image(
        retrieval_data_dict=retrieval_data_dict,
        image_root_dir=cfg['dataset']['images']['image_root'],
        image_type=cfg['dataset']['images']['image_type'],
        q_id=q_id,
        top_k=k
    )

    if images:
        return (images, sample), "success"
    else:
        logger.error(f"No images found for question ID {q_id}.")
        return None, "error"


def process_samples_multithreaded(data, processed_q_ids, cfg, k):
    """Process samples in parallel using multiprocessing"""

    retrieval_data_dict = load_retrieved_data(cfg['dataset']['retrieval']['output_file'])

    samples = []
    total_samples = 0
    skipped_samples = 0
    error_samples = 0

    with ThreadPoolExecutor(max_workers=min(64, os.cpu_count())) as executor:
        future_to_sample = {
            executor.submit(process_sample, sample, processed_q_ids, cfg, retrieval_data_dict, k): sample
            for sample in data
        }

        with tqdm(total=len(future_to_sample), desc="Processing samples") as pbar:
            for future in as_completed(future_to_sample):
                total_samples += 1
                result, status = future.result()

                if status == "success" and result:
                    samples.append(result)
                elif status == "skipped":
                    skipped_samples += 1
                elif status == "error":
                    error_samples += 1

                pbar.update(1)
                pbar.set_postfix({
                    'success': total_samples,
                    'skipped': skipped_samples,
                    'error': error_samples
                })

    logger.info(f"Total samples: {total_samples}, Skipped: {skipped_samples}, Error: {error_samples}, To process: {len(samples)}")

    return samples


def save_results_thread(result_queue, result_file, save_lock, total_samples):
    """Save results in a separate thread"""

    pbar = tqdm(total=total_samples, desc="Processing samples", leave=False)

    while True:
        try:
            result = result_queue.get(timeout=1)
            if result is None:
                break

            with save_lock:
                with open(result_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")

            pbar.update(1)
            pbar.set_postfix({"q_id": result.get('q_id', 'unknown')})

        except:
            continue
    
    pbar.close()


def worker_process_inference(worker_id, data_queue, result_queue, cfg, args, device_id):
    """Worker process for inference"""
    torch.cuda.set_device(device_id)
    device = f"cuda:{device_id}"

    logger.info(f"Worker {worker_id} started on device {device}")

    model = build_generator(
        model_name_or_path=cfg['dataset']['generation']['baseline_model'],
        device=device,
        max_pixels=args.max_pixels,
    )

    while True:
        try:
            sample_data = data_queue.get(timeout=1)
            if sample_data is None:
                break

            images, sample = sample_data
            question = sample['question']

            user_text = baseline_prompt.format(QUESTION=question)

            messages = [{
                "role": "user",
                "content": []
            }]

            for image in images:
                messages[0]['content'].append({
                    "type": "image",
                    "image": image,
                })
            
            messages[0]['content'].append({
                "type": "text",
                "text": user_text
            })

            response, latency = model.generate(
                messages=messages,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.do_sample,
                temperature=args.temperature,
            )

            prediction = extract_answer(response)
            sample['prediction'] = prediction
            sample['latency'] = latency

            result_queue.put(sample)


        except Exception as e:
            logger.error(f"Error in worker {worker_id}: {e}")
            continue


def process_rag_inference(args):
    """RAG inference for multiprocessing"""

    with open(args.yaml_file, 'r') as f:
        cfg = yaml.safe_load(f)

    for k in args.top_k:
        results_dir = cfg['dataset']['generation']['results_dir']
        data_file = cfg['dataset']['data']['normalized_file']
        result_file = f"{results_dir}/rag/top{k}.jsonl"
        result_path = Path(result_file).parent
        result_path.mkdir(parents=True, exist_ok=True)

        processed_q_ids = load_existing_results(result_file)

        with open(data_file, 'r') as f:
            if data_file.endswith('.jsonl'):
                data = [json.loads(line) for line in f]
            else:
                data = json.load(f)

        if not data:
            logger.error(f"No data found in the {data_file}.")
            return
        
        samples = process_samples_multithreaded(data, processed_q_ids, cfg, k)

        if not samples:
            logger.warning(f"No samples to process.")
            return
        
        num_workers = args.num_workers
        num_gpus = torch.cuda.device_count()

        if num_gpus == 0:
            logger.error("No CUDA devices available.")
            return
        
        logger.info(f"Using {num_workers} workers and {num_gpus} GPUs.")
        
        data_queue = mp.Queue()
        result_queue = mp.Queue()

        for sample in samples:
            data_queue.put(sample)

        for _ in range(num_workers):
            data_queue.put(None)

        save_lock = threading.Lock()
        save_thread = threading.Thread(
            target=save_results_thread,
            args=(result_queue, result_file, save_lock, len(samples))
        )
        save_thread.daemon = True
        save_thread.start()

        processes = []
        for i in range(num_workers):
            device_id = i % num_gpus
            p = mp.Process(
                target=worker_process_inference,
                args=(i, data_queue, result_queue, cfg, args, device_id)
            )
            p.start()
            processes.append(p)

        for p in processes:
            p.join()

        result_queue.put(None)
        save_thread.join()

        logger.info(f"Processing completed. Results saved to {result_file}")
    

def main():
    parser = argparse.ArgumentParser(description='RAG Basline - Inference with Multiprocessing')
    parser.add_argument("--yaml_file", type=str, required=True, help="Path to the YAML file")
    parser.add_argument("--device", type=str, default="cuda", help="Device to run the inference model on (e.g. 'cuda')")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of workers to use for multiprocessing")
    parser.add_argument("--max_pixels", type=int, default=1024*28*28, help="Maximum number of pixels")
    parser.add_argument("--max_new_tokens", type=int, default=4096, help="Maximum number of new tokens")
    parser.add_argument("--do_sample", type=bool, default=False, help="Whether to use sampling")
    parser.add_argument("--temperature", type=float, default=0, help="Temperature for sampling")
    parser.add_argument("--top_k", type=int, nargs="+", default=[1], help="One or more top-k values, e.g. --top_k 1 2 3")

    args = parser.parse_args()

    if mp.get_start_method(allow_none=True) is None:
        mp.set_start_method('spawn')
    
    process_rag_inference(args)

if __name__ == "__main__":
    logger.opt(colors=True).info(
        "<bold><cyan>"
        "   🚀  STARTING  RAG  BASELINE  INFERENCE"
        "</cyan></bold>"
    )
    main()