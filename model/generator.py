from abc import ABC, abstractmethod
from typing import Dict, Type
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
from transformers.utils.import_utils import is_flash_attn_2_available
import torch
import time

class Generator(ABC):

    @abstractmethod
    def generate(self, prompt: str):
        pass

GENERATOR_REGISTRY: Dict[str, Type[Generator]] = {}

def register_generator(name: str):
    def decorator(cls):
        GENERATOR_REGISTRY[name.lower()] = cls
        return cls
    return decorator

@register_generator("qwen2.5-vl")
class Qwen2_5_VL_Generator:
    def __init__(self, model_name_or_path: str, device: str = "cuda:0", max_pixels: int = 1024 * 28 * 28):
        self.device = device
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2" if is_flash_attn_2_available() else None,
            device_map={"": device},
        )
        self.processor = AutoProcessor.from_pretrained(model_name_or_path)

    def generate(self, messages: list, max_new_tokens: int = 4096, do_sample: bool = False, temperature: float = 0.0):
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=text,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.device)

        start_time = time.time()
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=do_sample, temperature=temperature)
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        end_time = time.time()
        latency = round(end_time - start_time, 2)
        prediction = output_text[0].strip()

        return prediction, latency

def build_generator(
    model_name_or_path: str,
    device: str = "cuda:0",
    max_pixels: int = 1024 * 28 * 28,
    **kwargs
) -> Generator:
    name = model_name_or_path.lower()

    for key, generator_cls in GENERATOR_REGISTRY.items():
        if key in name:
            return generator_cls(
                model_name_or_path=model_name_or_path,
                device=device,
                max_pixels=max_pixels,
                **kwargs
            )

    raise ValueError(
        f"Unknown retriever type for model_name_or_path: {model_name_or_path}. "
        f"Available retrievers: {list(GENERATOR_REGISTRY.keys())}"
    )


