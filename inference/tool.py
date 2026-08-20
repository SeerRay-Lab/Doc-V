import json
import re
import torch
from pathlib import Path
import numpy as np
from transformers.utils.import_utils import is_flash_attn_2_available
from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor

class Doc_Tool:
    def __init__(self, device, image_dir, embedding_dir):
        self.model = ColQwen2_5.from_pretrained(
            "vidore/colqwen2.5-v0.2",
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2" if is_flash_attn_2_available() else None,
            device_map={"": device}
        )
        self.processor = ColQwen2_5_Processor.from_pretrained("vidore/colqwen2.5-v0.2")
        self.image_dir = image_dir
        self.embedding_dir = embedding_dir

    def call_fetch_page(self, page_list: str, doc_id: str, total_pages: int):

        pages = []
        tool_returned_str = "[Image Fetch Results]\n"
        tool_returned_images = []

        try:
            pages = json.loads(page_list)
            if not isinstance(pages, list):
                raise ValueError
            pages = [int(p) for p in pages]
        except Exception:
            tokens = re.split(r"[,\s]+", page_list.strip())
            pages = [int(t) for t in tokens if t.isdigit()]

        if not pages or not all(isinstance(p, int) for p in pages):
            tool_returned_str += "Tool Call Format Error: Please provide a list of page indices in <fetch_page> tag, such as [1, 2, 3].\n"
            tool_stat = {
                "success": False,
                "error": "Invalid page_list format",
                "num_images": 0,
            }
            return tool_returned_str, tool_returned_images, tool_stat, pages

        out_of_range_pages = []


        for page_index in pages:
            if page_index < 1 or page_index > total_pages:
                out_of_range_pages.append(page_index)
                continue

            page = page_index - 1
            image_file = f"{self.image_dir}/{doc_id}_{page}.jpg"

            if not Path(image_file).exists():
                raise FileNotFoundError(f"Image file not found: {image_file}")

            tool_returned_images.append(image_file)
            tool_returned_str += f"Page Index: {page_index}\n"
        
        if out_of_range_pages:
            tool_returned_str += (
                f"The original document has {total_pages} pages in total. "
                f"The requested page(s) {out_of_range_pages} are out of range.\n"
            )

        tool_stat = {
            "success": True,
            "num_images": len(tool_returned_images),
        }

        return tool_returned_str, tool_returned_images, tool_stat, pages

    def call_retrieval_page(self, text_query, retrieved_indices, top_k: int, doc_id: str):

        tool_returned_images = []
        tool_returned_str = "[Image Retrieval Results]\n"

        model = self.model.eval()
        processor = self.processor

        query = [text_query]

        if isinstance(retrieved_indices, np.ndarray):
            retrieved_indices = retrieved_indices.tolist()

        embedding_file = Path(self.embedding_dir) / doc_id / "embedding.pt"

        if not embedding_file.exists():
            raise FileNotFoundError(f"Embedding file not found: {embedding_file}")
        
        image_embeddings = torch.load(embedding_file, map_location="cpu").to(model.device)
        batch_query = processor.process_queries(query).to(model.device)

        with torch.no_grad():
            query_embeddings = model(**batch_query)

        score = processor.score_multi_vector(query_embeddings, image_embeddings)
        scores = score.cpu().numpy().flatten()
        sorted_indices = scores.argsort()[::-1]

        page_rank = (sorted_indices + 1).tolist()
        page_rank = [idx for idx in page_rank if idx not in retrieved_indices][:top_k]

        if page_rank:
            for page_index in page_rank:
                page = page_index - 1
                image_file = f"{self.image_dir}/{doc_id}_{page}.jpg"

                if not Path(image_file).exists():
                    raise FileNotFoundError(f"Image file not found: {image_file}")

                tool_returned_images.append(image_file)
                tool_returned_str += f"Page Index: {page_index}\n"

        else:
            tool_returned_str += f"All pages have been retrieved. Now you need to provide the answer based on the question."

        tool_stat = {
            "success": True,
            "num_images": len(tool_returned_images),
        }

        return tool_returned_str, tool_returned_images, tool_stat, page_rank

