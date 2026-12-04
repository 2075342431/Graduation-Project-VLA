"""冻结本机 Qwen3-VL，保存纯图像向量与参考帧的模型描述。"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import h5py
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from vla.backbones.qwen3vl import DEFAULT_MODEL, load_image

SPEC = ROOT / "configs/tasks/research/v7_a_memory_retrieval_v1.json"
PROMPT = ('请用一句简短中文客观描述画面中最明显的固定设施及其颜色、形状，'
          '例如建筑、水罐、棚架、果树通道。只写实际可见内容，最多 50 字。')


def sha256(path):
    digest=hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_vision(model_path, device):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(device).eval().requires_grad_(False)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    return model, processor


@torch.inference_mode()
def image_embeddings(model, processor, jpegs, device):
    images = [load_image(jpeg, 448) for jpeg in jpegs]
    batch = processor.image_processor(images=images, return_tensors="pt").to(device)
    tokens, _ = model.model.get_image_features(batch["pixel_values"], batch["image_grid_thw"])
    pooled = torch.stack([image.float().mean(dim=0) for image in tokens])
    return F.normalize(pooled, p=2, dim=-1).cpu().numpy()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--model",type=Path,default=Path(DEFAULT_MODEL))
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--batch",type=int,default=12)
    parser.add_argument("--caption-reference",action="store_true")
    args=parser.parse_args()
    if args.batch < 1:
        parser.error("--batch 必须为正")
    model, processor = load_vision(args.model, args.device)
    spec=json.loads(SPEC.read_text(encoding="utf-8"))
    features, captions = [], {}
    with h5py.File(args.source,"r") as data, torch.inference_mode():
        rgb=data["rgb_jpeg"]
        if data.attrs["scene_id"] != spec["scene_id"]:
            raise ValueError("图像属于其他场景版本")
        for start in range(0,len(rgb),args.batch):
            images = [row.tobytes() for row in rgb[start:start + args.batch]]
            features.append(image_embeddings(model, processor, images, args.device))
            if start==0 or (start//args.batch+1)%10==0:
                print(f"image embeddings {min(start+args.batch,len(rgb))}/{len(rgb)}",flush=True)
        if args.caption_reference:
            ids=sorted({i for place in spec["landmarks"].values() for i in place["reference_frames"]})
            for i in ids:
                image=load_image(rgb[i].tobytes(),448)
                messages=[{"role":"user","content":[{"type":"image","image":image},{"type":"text","text":PROMPT}]}]
                inputs=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                                      return_dict=True,return_tensors="pt").to(args.device)
                ids_out=model.generate(**inputs,max_new_tokens=48,do_sample=False)
                generated=ids_out[0,inputs["input_ids"].shape[1]:]
                captions[str(i)]=processor.decode(generated,skip_special_tokens=True).strip()
                print(f"caption {i}: {captions[str(i)]}", flush=True)
    result={
        "encoder": "Qwen3-VL-2B-Instruct visual tower, merged image tokens mean pooled and L2-normalized",
        "checkpoint_path":str(args.model.resolve()),"checkpoint_sha256":sha256(args.model/"model.safetensors"),
        "max_edge":448,"input_archive":str(args.source.resolve()),"input_sha256":sha256(args.source),
        "frame_count":sum(len(batch) for batch in features),"captions":captions,
    }
    args.out.parent.mkdir(exist_ok=True,parents=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.NamedTemporaryFile(dir=args.out.parent,prefix=".encoding_",delete=False) as handle:
        temporary=Path(handle.name)
        np.savez_compressed(handle,features=np.concatenate(features),metadata=json.dumps(result,ensure_ascii=False))
        temporary.chmod(0o644)
    temporary.replace(args.out)


if __name__=="__main__":
    main()
