from PIL import Image
import base64
from pathlib import Path
import io


def load_image(img_data):
    """Convert image data to PIL Image"""
    if isinstance(img_data, Image.Image):
        return img_data
    
    if isinstance(img_data, dict):
        if "bytes" in img_data:
            return Image.open(io.BytesIO(img_data["bytes"]))
        elif "image_base64" in img_data:
            img_bytes = base64.b64decode(img_data["image_base64"])
            return Image.open(io.BytesIO(img_bytes))
        elif "image" in img_data:
            return load_image(img_data["image"])
    
    if isinstance(img_data, Path):
        return Image.open(str(img_data))


    if isinstance(img_data, str):
        if img_data.startswith("data:image;base64,"):
            img_base64 = img_data[len("data:image;base64,"):]
            img_bytes = base64.b64decode(img_base64)
            return Image.open(io.BytesIO(img_bytes))
        elif os.path.exists(img_data):
            return Image.open(img_data)
        else:
            img_bytes = base64.b64decode(img_data)
            return Image.open(io.BytesIO(img_bytes))
    
    if isinstance(img_data, (bytes, bytearray)):
        return Image.open(io.BytesIO(img_data))
    
    raise ValueError(f"Unsupported image data type: {type(img_data)}")