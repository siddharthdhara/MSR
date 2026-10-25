# Verbatim excerpts from TIGER-AI-Lab/Pixel-Reasoner (MIT), file
# curiosity_driven_rl/openrlhf/trainer/ppo_utils/experience_maker.py (and openrlhf/datasets/prompts_dataset.py for VCOT).
# See LOCAL_PATCHES.md for the (small) list of edits. Only the image-crop tool path is kept.
import json
from PIL import Image
from qwen_vl_utils import smart_resize
from qwen_agent.tools.base import BaseTool, register_tool

IMAGE_FACTOR = 28
# prompts_dataset.py templates['vcot'] (the `sys=vcot` setting used by the official eval scripts)
VCOT = "\n\nGuidelines: Understand the given visual information and the user query. Determine if it is beneficial to employ the given visual operations (tools). For a video, we can look closer by `select_frames`. For an image, we can look closer by `crop_image`. Reason with the visual information step by step, and put your final answer within \\boxed{}."
# templates['notool'] (official `sys=notool` setting: no tools in the prompt) -> used for our matched no-tool control
NOTOOL = "\n\nPlease think step by step, and put your final answer within \\boxed{}."

def to_rgb(pil_image):
    if pil_image.mode == 'RGBA':
        white_background = Image.new("RGB", pil_image.size, (255, 255, 255))
        white_background.paste(pil_image, mask=pil_image.split()[3])
        return white_background
    return pil_image.convert("RGB")

@register_tool("select_frames")
class SelectFrames(BaseTool):
    @property
    def description(self):
        return """
Select frames from a video.
""".strip()

    parameters = {
        "type": "object",
        "properties": {
            "target_frames": {
                "type": "array",
                "description": "List of frame indices to select from the video (no more than 8 frames in total).",
                "items": {
                    "type": "integer",
                    "description": "Frame index from 1 to 16."
                }
            }
        },
        "required": ["target_frames"]
    }

    def call(self, images, target_frames):
        return [images[tgt] for tgt in target_frames]

@register_tool("crop_image_normalized")
class CropImageNormalized(BaseTool):
    @property
    def description(self):
        return """
Zoom in on the image based on the bounding box coordinates. It is useful when the object or text in the image is too small to be seen.
""".strip()

    parameters = {
        "type": "object",
        "properties": {
            "bbox_2d": {
                "type": "array",
                "description": "coordinates for bounding box of the area you want to zoom in. Values should be within [0.0,1.0].",
                "items": {
                    "type": "number",
                }
            },
            "target_image":{
                "type": "number",
                "description": "The index of the image to crop. Index from 1 to the number of images. Choose 1 to operate on original image."
            }
        },
        "required": ["bbox_2d", "target_image"]
    }

    def call(self, image, bbox_2d,  padding=0.1):
        """
        Crop the image based on the bounding box coordinates.
        """
        img_x, img_y = image.size
        if bbox_2d[0] < 1 and bbox_2d[1] < 1 and bbox_2d[2] < 1 and bbox_2d[3] < 1:
            normalized_bbox_2d = (float(bbox_2d[0])-padding, float(bbox_2d[1])-padding, float(bbox_2d[2])+padding, float(bbox_2d[3])+padding)
        else:
            normalized_bbox_2d = (float(bbox_2d[0])/img_x-padding, float(bbox_2d[1])/img_y-padding, float(bbox_2d[2])/img_x+padding, float(bbox_2d[3])/img_y+padding)
        normalized_x1, normalized_y1, normalized_x2, normalized_y2 = normalized_bbox_2d
        normalized_x1 =min(max(0, normalized_x1), 1)
        normalized_y1 =min(max(0, normalized_y1), 1)
        normalized_x2 =min(max(0, normalized_x2), 1)
        normalized_y2 =min(max(0, normalized_y2), 1)
        cropped_img = image.crop((normalized_x1*img_x, normalized_y1*img_y, normalized_x2*img_x, normalized_y2*img_y))
        w, h = cropped_img.size
        assert w > 28 and h > 28, f"Cropped image is too small: {w}x{h}"
        return cropped_img

tool_end = '</tool_call>'
tool_start = '<tool_call>'

def parse_last_tool(output_text):
    return json.loads(output_text.split(tool_start)[-1].split(tool_end)[0])

def crop_image_normalized(image, bbox_2d,  padding=0.1):
    return CropImageNormalized().call(image, bbox_2d, padding)

def resize_cropped(image, min_pixels, max_pixels):
    image = to_rgb(image)
    width, height = image.size
    resized_height, resized_width = smart_resize(height, width, factor=IMAGE_FACTOR, min_pixels=min_pixels, max_pixels=max_pixels)
    return image.resize((resized_width, resized_height))
