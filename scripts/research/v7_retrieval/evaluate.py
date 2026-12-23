"""评测 V7 文字召回、视觉确认、位姿辅助和相似果行的误选。"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import unicodedata

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "configs/tasks/research/v7_a_memory_retrieval_v1.json"
LANE_TERMS = ("果树通道", "果树行", "果行", "行道")
MODELS = ("image", "text_image", "text_image_pose")


@dataclass
class ObservationBank:
    place_frames: dict
    lane_frames: dict
    image_vectors: np.ndarray
    poses: np.ndarray

    def rank(self, query_vector, query_pose, names, category, method):
        index = self.place_frames if category == "landmark" else self.lane_frames
        values = []
        for key in names:
            ids = index[key]
            vision = self.image_vectors[ids] @ query_vector
            if method in ("text_image_pose", "pose"):
                distance = np.linalg.norm(self.poses[ids, :2] - query_pose[:2], axis=1)
                sigma = 9.0 if category == "landmark" else 4.5
                spatial = np.exp(-distance / sigma)
                if category == "landmark":
                    yaw_similarity = (1.0 + np.cos(self.poses[ids, 2] - query_pose[2])) / 2.0
                    spatial *= 0.70 + 0.30 * yaw_similarity
                score = spatial if method == "pose" else 0.55 * vision + 0.45 * spatial
            else:
                score = vision
            chosen = int(np.argmax(score))
            values.append({"place":key, "score":float(score[chosen]), "visual_cosine":float(vision[chosen]),
                           "reference_frame":int(ids[chosen])})
        return sorted(values,key=lambda row:(-row["score"],row["place"]))


def sha256(path):
    digest=hashlib.sha256()
    with path.open("rb") as data:
        for item in iter(lambda:data.read(2**20), b""):
            digest.update(item)
    return digest.hexdigest()


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC",text).casefold() if c.isalnum())


def query_terms(text,vocabulary):
    text=normalize(text)
    unmatched=set(range(len(text)))
    terms=[]
    for word in sorted(vocabulary,key=lambda k:(-len(k),k)):
        start=text.find(word)
        while start>=0:
            span=set(range(start,start+len(word)))
            if span<=unmatched:
                terms.append(word)
                unmatched-=span
            start=text.find(word,start+1)
    return terms


def recall(text, documents, vocabulary):
    terms=query_terms(text,vocabulary)
    score={
        name:max((sum(len(word) for word in terms if word in body) for body in bodies),default=0)
        for name,bodies in documents.items()
    }
    best=max(score.values(),default=0)
    return {"terms":terms,"candidates":sorted(name for name, value in score.items() if best>0 and best==value)}


def lane_references(spec, truth):
    metadata=json.loads((ROOT/spec["scene_dir"]/"metadata.json").read_text(encoding="utf-8"))
    output={}
    for i,task in enumerate(metadata["navigation"]["tasks"],1):
        x,bottom,_=task["spawn"]
        _,top,_=task["goal"]
        lateral=1.55 if i==3 else 0.76
        valid=(np.abs(truth[:,0]-x)<lateral)&(truth[:,1]>bottom+1.3)&(truth[:,1]<top-1.3)&(np.abs(np.sin(truth[:,2]))>0.88)
        frames=np.flatnonzero(valid)[::5]
        if not len(frames):
            raise ValueError(f"果行 {i} 缺少参考观测")
        output[f"lane_{i}"]=frames
    return output


def align_pose(query,ref_estimate,ref_truth):
    anchor=ref_estimate[0]
    origin=ref_truth[0]
    yaw=math.remainder(anchor[2]-origin[2], math.tau)
    c,s=math.cos(yaw),math.sin(yaw)
    mapped=np.array([*(anchor[:2]+np.array([[c,-s],[s,c]])@(query[:2]-origin[:2])),query[2]+yaw])
    return mapped


def threshold(calibration,branch):
    rows=[(row["expected"],row["methods"][branch][0]) for row in calibration]
    positives=sum(expected is not None for expected,_ in rows)
    negatives=len(rows)-positives
    if not positives or not negatives:
        raise ValueError("校准需包含目标出现和无索引目标两组")
    scores=sorted({top["score"] for _,top in rows})
    splits=[-math.inf,*((a+b)/2 for a,b in zip(scores,scores[1:])),math.inf]
    def quality(cut):
        good=sum(expected is not None and best["place"]==expected and best["score"]>=cut for expected,best in rows)
        reject=sum(expected is None and best["score"]<cut for expected,best in rows)
        return (good/positives+reject/negatives)/2
    cut=max(splits,key=lambda value:(quality(value),value))
    return float(np.clip(cut,-2.0,2.0))


def text_metrics(rows,source):
    def exact(row):
        return set(row[source]["candidates"])==set(row["expected"])
    unique=[r for r in rows if r["kind"]=="unique"]
    ambiguous=[r for r in rows if r["kind"]=="ambiguous"]
    absent=[r for r in rows if r["kind"]=="unindexed"]
    return {
        "unique_recalled":sum(bool(set(r[source]["candidates"])&set(r["expected"])) for r in unique),
        "unique_total":len(unique), "ambiguous_exact":sum(exact(r) for r in ambiguous),
        "ambiguous_total":len(ambiguous), "unindexed_rejected":sum(exact(r) for r in absent),
        "unindexed_total":len(absent),
    }


def match_metrics(rows,mode,cutoff=None):
    positive=[r for r in rows if r["expected"] is not None]
    negative=[r for r in rows if r["expected"] is None]
    works=lambda r:r["methods"][mode][0]["place"]==r["expected"]
    counts={"rank1_correct":sum(works(r) for r in positive),"positive_total":len(positive)}
    if cutoff is not None:
        accepted=lambda r:r["methods"][mode][0]["score"]>=cutoff
        counts.update(threshold=cutoff,confirmed_correct=sum(works(r) and accepted(r) for r in positive),
                      negative_rejected=sum(not accepted(r) for r in negative),negative_total=len(negative),
                      confirmed_wrong=sum(not works(r) and accepted(r) for r in positive))
    return counts


def build_memory(out, reference, spec, bank, captions, evidence, metadata):
    locs={i:[] for i in range(len(bank.poses))}
    for label,ids in {**bank.place_frames,**bank.lane_frames}.items():
        for index in ids:
            locs[int(index)].append(label)
    with (out/"memory_index.jsonl").open("x",encoding="utf-8") as index:
        for i, pose in enumerate(bank.poses):
            ids=locs[i]
            text=[]
            words=set()
            for label in ids:
                if label in spec["landmarks"]:
                    material=spec["landmarks"][label]
                    text.append(material["description"])
                    words.update(material["keywords"])
                else:
                    text.append("V7 果树行间通道")
                    words.update(LANE_TERMS)
            item={
                "scene_id":spec["scene_id"],"memory_id":spec["memory_id"],"frame":i,
                "sim_time_s":float(evidence["time_s"][i]),"map_version":int(evidence["map_version"][i]),
                "pose_map_xy_yaw":pose.tolist(),"places":ids,"reviewed_descriptions":text,
                "model_caption":captions.get(str(i)),"keywords":sorted(words),
                "rgb_archive":str(reference.resolve()),"rgb_dataset":"rgb_jpeg",
                "embedding_archive":str((out/"reference_embeddings.npz").resolve()),
                "encoder_sha256":metadata["checkpoint_sha256"],
            }
            index.write(json.dumps(item,ensure_ascii=False)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    out=args.out
    spec=json.loads(SPEC.read_text(encoding="utf-8"))
    ref=np.load(out/"reference_embeddings.npz")
    qry=np.load(out/"holdout_embeddings.npz")
    ref_meta=json.loads(ref["metadata"].item())
    qry_meta=json.loads(qry["metadata"].item())
    assert ref_meta["checkpoint_sha256"]==qry_meta["checkpoint_sha256"]
    assert ref_meta["input_sha256"]==sha256(args.reference)
    assert qry_meta["input_sha256"]==sha256(out/"holdout.h5")
    captions=ref_meta["captions"]
    manual={}
    automatic={}
    words=set()
    for name,place in spec["landmarks"].items():
        terms=[normalize(word) for word in place["keywords"]]
        words.update(terms)
        manual[name]=[normalize(place["description"]+"".join(place["keywords"]))]
        automatic[name]=[normalize(captions[str(i)]) for i in place["reference_frames"]]
    for i in range(1,6):
        words.update(LANE_TERMS)
        manual[f"lane_{i}"]=["".join(LANE_TERMS)]
        automatic[f"lane_{i}"]=manual[f"lane_{i}"]  # 果行类别只做通道词的歧义对照
    text=[{**case,"curated":recall(case["text"],manual,words),
           "auto_caption":recall(case["text"],automatic,words)} for case in spec["text_cases"]]
    with h5py.File(args.reference,"r") as source, h5py.File(out/"holdout.h5","r") as held:
        refs=source["base_pose_map_xy_yaw"][:]
        truth=source["sim_odom_pose_xy_yaw_audit"][:]
        bank=ObservationBank(
           {name:np.array(place["reference_frames"]) for name,place in spec["landmarks"].items()},
           lane_references(spec,truth),ref["features"],refs)
        episodes=json.loads(held.attrs["episodes_json"])
        if len(episodes) != len(spec["clips"]):
            raise ValueError("采集回合数量与评测配置不一致")
        next_frame = 0
        for episode, clip in zip(episodes, spec["clips"]):
            if any(episode[key] != clip[key] for key in ("id", "spawn")):
                raise ValueError(f"采集回合与评测配置不一致 {episode['id']}")
            if episode["status"] != "succeeded" or episode["begin"] != next_frame:
                raise ValueError(f"采集回合不完整 {episode['id']}")
            next_frame = episode["end"]
        if next_frame != len(held["rgb_jpeg"]) or next_frame != len(qry["features"]):
            raise ValueError("留出帧数与回合或向量数量不一致")
        reference_images = {hashlib.sha256(image.tobytes()).digest() for image in source["rgb_jpeg"]}
        if any(hashlib.sha256(image.tobytes()).digest() in reference_images for image in held["rgb_jpeg"]):
            raise ValueError("参考记忆与留出回合存在相同的 JPEG 帧")
        landmarks,rows=[],[]
        q_features=qry["features"]
        for clip, episode in zip(spec["clips"], episodes):
            i=(episode["begin"]+episode["end"])//2
            query=q_features[i]
            pose=align_pose(held["xy_yaw"][i],refs,truth)
            base={"clip":clip["id"],"split":clip["split"],"view":clip["view"],
                  "frame":i,"pose_map_xy_yaw":pose.tolist()}
            if "lane" in clip:
                truth_lane=f'lane_{clip["lane"]}'
                rows.append({**base,"expected":truth_lane,"methods":{
                    mode:bank.rank(query,pose,bank.lane_frames,"lane",mode)
                    for mode in ("image","pose","text_image_pose")
                }})
                continue
            label=clip["place"]
            text_query=clip["text_query"]
            options=recall(text_query,manual,words)["candidates"]
            options=[value for value in options if value in bank.place_frames]
            landmarks.append({**base,"expected":label,"text_query":text_query,"lexical_candidates":options,
                              "methods":{
                                  "image":bank.rank(query,pose,bank.place_frames,"landmark","image"),
                                  "text_image":bank.rank(query,pose,options,"landmark","image"),
                                  "text_image_pose":bank.rank(query,pose,options,"landmark","text_image_pose"),
                              }})
        build_memory(out,args.reference,spec,bank,captions,source,ref_meta)
    cal=[row for row in landmarks if row["split"]=="calibration"]
    held=[row for row in landmarks if row["split"]=="test"]
    landmark_metrics={}
    for mode in MODELS:
        cut=threshold(cal,mode)
        landmark_metrics[mode]=match_metrics(held,mode,cut)
        for row in held:
            row["methods"][mode][0]["accepted"]=row["methods"][mode][0]["score"]>=cut
    report={
        "memory_id":spec["memory_id"],"scene_id":spec["scene_id"],"reference_frames":len(ref["features"]),
        "reference_landmark_images":{name:len(ids) for name,ids in bank.place_frames.items()},
        "reference_row_images":{name:len(ids) for name,ids in bank.lane_frames.items()},
        "model_caption_count":len(captions),"holdout_frames":len(qry["features"]),
        "calibration_clips":len(cal),"heldout_landmark_clips":len(held),"heldout_row_clips":len(rows),
        "text":{mode:text_metrics(text,mode) for mode in ("curated","auto_caption")},
        "landmark_matching":landmark_metrics,
        "row_matching":{
            mode:{**match_metrics(rows,mode), "by_view":{
                view:match_metrics([row for row in rows if row["view"]==view],mode)
                for view in ("向北","向南")
            }}
            for mode in ("image","pose","text_image_pose")
        },
        "text_cases":text,"landmark_cases":held,"row_cases":rows,
    }
    (out/"retrieval_results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    short={k:v for k,v in report.items() if not k.endswith("_cases")}
    print(json.dumps(short,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
