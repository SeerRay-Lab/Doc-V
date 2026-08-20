import json
import yaml
import argparse
import threading
import multiprocessing as mp
import torch
from pathlib import Path
import re
from qwen_vl_utils import process_vision_info
import os
import time
from model.generator import build_generator
from prompt.prompt import agent_prompt
from inference.tool import Doc_Tool
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

def extract_summary(think_text: str) -> str:
    """
    Extract the content of \\boxed{summary}{ ... } from the <think> in the model output.
    """
    match = re.search(r'\\boxed{summary}\{(.*?)\}', think_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""

def extract_answer(answer_text: str) -> str:
    """
    Extract the content of \\boxed{short_answer}{ ... } from the <answer> in the model output.
    """
    match = re.search(r'\\boxed{short_answer}\{(.*?)\}', answer_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""

def load_retrieved_data(retrieval_file):
    """Load retrieved data"""
    if not os.path.exists(retrieval_file):
        print(f"Retrieval file not found: {retrieval_file}")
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


def load_existing_results(result_file):
    """Load existing results"""
    existing_q_ids = set()
    if os.path.exists(result_file):
        with open(result_file, 'r') as f:
            for line in f:
                data = json.loads(line)
                existing_q_ids.add(data['q_id'])
    return existing_q_ids


def worker_process_inference(worker_id, data_queue, result_queue, cfg, args, device_id):

    torch.cuda.set_device(device_id)
    device = f"cuda:{device_id}"

    print(f"Worker {worker_id} started on device {device}")

    model = build_generator(
        model_name_or_path=cfg['dataset']['generation']['agent_model'],
        model_type="qwen2.5-vl",
        device=device,
        max_pixels=args.max_pixels,
    )

    doc_tool = Doc_Tool(
        device=device,
        image_dir=cfg['dataset']['images']['image_root'],
        embedding_dir=cfg['dataset']['retrieval']['image_embedding_dir']
    )

    while True:
        sample_data = data_queue.get(timeout=1)
        if sample_data is None:
            break
        
        q_id = sample_data['q_id']
        doc_id = sample_data['doc_id']
        question = sample_data['question']

        conversation_log = []

        retrieved_data_dict = load_retrieved_data(cfg['dataset']['retrieval']['output_file'])
        total_pages = len(retrieved_data_dict[q_id]['page_rank'])
        result_dir = cfg['dataset']['generation']['results_dir']

        top_k = min((total_pages // 10) + 1, 4)

        retrieved_idx = []

        thumbnail_dir = Path(cfg['dataset']['thumbnails']['thumbnail_root'])
        pattern = f"{doc_id}_*.jpg"
        thumbnail_files = sorted(thumbnail_dir.glob(pattern))
        thumbnails = [str(p) for p in thumbnail_files]

        round_1_prompt = agent_prompt.replace("{question}", question)

        retrieval_rounds = 0
        fetch_rounds = 0
        current_i = 0
        max_iterations = args.max_iterations
        answer = ""
        is_answer = False
        messages = []
        accumulated_summary = ""

        start_time = time.time()
        while current_i < max_iterations and not is_answer:
            if current_i == 0:
                message = {
                    "role": "user",
                    "content": []
                }

                for thumbnail in thumbnails:
                    message["content"].append(
                        {"type": "image", "image": thumbnail}
                    )

                message["content"].append(
                    {"type": "text", "text": f"{round_1_prompt}"}
                )

                messages.append(message)

            reply , _ = model.generate(messages, max_new_tokens=args.max_new_tokens, do_sample=args.do_sample)
            print(reply)

            conversation_log.append({
                "turn": current_i,
                "role": "user",
                "content": message["content"]
            })

            conversation_log.append({
                "turn": current_i,
                "role": "assistant",
                "content": reply.strip()
            })

            messages.append({
                "role": "assistant",
                "content": [
                    {"type":"text", "text": reply}
                ]
            })

            summary = extract_summary(reply)
            if summary:
                accumulated_summary += summary

            retrieval_match = re.search(r'<page_retrieval>([\s\S]*?)</page_retrieval>', reply)
            fetch_match = re.search(r'<fetch_page>([\s\S]*?)</fetch_page>', reply)
            answer_match = re.search(r'<answer>([\s\S]*?)</answer>', reply)

            if retrieval_match:
                retrieval_rounds += 1
                text_to_search = retrieval_match.group(1)
                tool_returned_str, tool_returned_images, tool_stat, page_idx = doc_tool.call_retrieval_page(
                    text_query = text_to_search,
                    retrieved_indices = retrieved_idx,
                    top_k = top_k,
                    doc_id = doc_id
                )

                retrieved_idx.extend(page_idx)

                message = {
                    "role": "user",
                    "content": []
                }
                for image in tool_returned_images:
                    message["content"].append(
                        {"type": "image", "image": image, "max_pixels": args.max_pixels}
                    )
                summary_text = ""
                if accumulated_summary.strip():
                    summary_text = f"\n\n[Previously Resolved Information]\n{accumulated_summary}"
                message["content"].append(
                    {"type": "text", "text": f"{tool_returned_str}{summary_text}"}
                )
                messages.append(message)
            
            elif fetch_match:
                fetch_rounds += 1
                page_list = fetch_match.group(1)
                tool_returned_str, tool_returned_images, tool_stat, page_idx = doc_tool.call_fetch_page(page_list, doc_id, total_pages)

                retrieved_idx.extend(page_idx)

                message = {
                    "role": "user",
                    "content": []
                }
                for image in tool_returned_images:
                    message["content"].append(
                        {"type": "image", "image": image, "max_pixels": args.max_pixels}
                    )
                summary_text = ""
                if accumulated_summary.strip():
                    summary_text = f"\n\n[Previously Resolved Information]\n{accumulated_summary}"
                message["content"].append(
                    {"type": "text", "text": f"{tool_returned_str}{summary_text}"}
                )
                messages.append(message)

            elif answer_match:
                answer = answer_match.group(1)
                answer = extract_answer(answer)
                is_answer = True

            current_i += 1
        
        end_time = time.time()
        if answer:
            sample_data["prediction"] = answer
            sample_data["retrieved_pages"] = retrieved_idx
            sample_data["retrieval_rounds"] = retrieval_rounds
            sample_data["fetch_rounds"] = fetch_rounds
            sample_data["latency"] = round(end_time - start_time, 2)
            result_queue.put(sample_data)
        else:
            sample_data["prediction"] = "[\"not-answerable\"]"
            sample_data["retrieved_pages"] = retrieved_idx
            sample_data["retrieval_rounds"] = retrieval_rounds
            sample_data["fetch_rounds"] = fetch_rounds
            sample_data["latency"] = round(end_time - start_time, 2)
            result_queue.put(sample_data)
        
        log_dir = Path(f"{result_dir}/agent/{args.output}_logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{q_id}.json"

        with open(log_path, "w", encoding="utf-8") as f_log:
            json.dump(conversation_log, f_log, indent=4)



def process_sample(sample, processed_q_ids, cfg, retrieval_data_dict):
    """Process a single sample"""
    q_id = sample['q_id']

    if q_id in processed_q_ids:
        return None, "skipped"
    
    if q_id not in retrieval_data_dict:
        print(f"Question ID {q_id} not found in retrieved data.")
        return None, "error"
    
    return sample, "success"


def process_samples_multithreaded(data, processed_q_ids, cfg):
    """Process samples in parallel using multiprocessing"""

    retrieval_data_dict = load_retrieved_data(cfg['dataset']['retrieval']['output_file'])

    samples = []
    total_samples = 0
    skipped_samples = 0
    error_samples = 0

    with ThreadPoolExecutor(max_workers=min(64, os.cpu_count())) as executor:
        future_to_sample = {
            executor.submit(process_sample, sample, processed_q_ids, cfg, retrieval_data_dict): sample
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

    print(f"Total samples: {total_samples}, Skipped: {skipped_samples}, Error: {error_samples}, To process: {len(samples)}")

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


def process_agent_inference(args):

    with open(args.yaml_file, 'r') as f:
        cfg = yaml.safe_load(f)

    result_dir = cfg['dataset']['generation']['results_dir']
    data_file = cfg['dataset']['data']['normalized_file']
    result_file = f"{result_dir}/agent/{args.output}.jsonl"
    result_path = Path(result_file).parent
    result_path.mkdir(parents=True, exist_ok=True)
    
    processed_q_ids = load_existing_results(result_file)

    with open(data_file, 'r') as f:
        if data_file.endswith('.jsonl'):
            data = [json.loads(line) for line in f]
        else:
            data = json.load(f)

    if not data:
        print(f"No data found in the {data_file}.")
        return
    
    samples = process_samples_multithreaded(data, processed_q_ids, cfg)

    if not samples:
        print("No samples to process.")
        return

    num_workers = args.num_workers
    num_gpus = torch.cuda.device_count()

    if num_gpus == 0:
        print("No CUDA devices available.")
        return
    
    print(f"Using {num_workers} workers and {num_gpus} GPUs.")
    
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

    print(f"Processing completed. Results saved to {result_file}")


def main():
    parser = argparse.ArgumentParser(description='DOC AGENT - Inference with Multiprocessing')
    parser.add_argument("--yaml_file", type=str, required=True, help="Path to the YAML file")
    parser.add_argument("--device", type=str, default="cuda", help="Device to run the inference model on (e.g. 'cuda')")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of workers to use for multiprocessing")
    parser.add_argument("--max_pixels", type=int, default=1024*28*28, help="Maximum number of pixels")
    parser.add_argument("--max_new_tokens", type=int, default=4096, help="Maximum number of new tokens")
    parser.add_argument("--do_sample", type=bool, default=False, help="Whether to use sampling")
    parser.add_argument("--max_iterations", type=int, default=10, help="Maximum number of iterations")
    parser.add_argument("--output", type=str, default="doc-v", help="Output file name")


    args = parser.parse_args()

    if mp.get_start_method(allow_none=True) is None:
        mp.set_start_method('spawn')
    
    process_agent_inference(args)

if __name__ == "__main__":
    main()