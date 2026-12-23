"""Closed-loop collection and evaluation for the refined-orchard candidate pilot."""
import argparse
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import rclpy
import torch
from geometry_msgs.msg import Twist
from PIL import Image
from std_msgs.msg import String

from agri_task_runtime import PhysicsMonitor
from capture_field_diagnostics import Capture, pose, stamp
from fit import save_rows
from model import CandidateHead, label, paths_from_geometry, scan_input, select_path, visual_summary
from orchard_dynamic_rollout import Recorder
from vla.backbones.qwen3vl import Qwen3VLBackbone
from vla_policy_qwen import QwenPolicy, waypoint_lookahead

SCENE = "agri_e41e3aae6f22d1811661"
PROMPT = "Follow the current orchard lane straight ahead and stop at the headland."
END = 28.
ROWS = {1:5.5, 2:10., 3:14.5}
CONSTRAINTS = SimpleNamespace(lookahead=.70,max_v=.40,max_w=.40)
COLLECT = (("train_center",1,6.,0.,0.,10.), ("train_left",2,12.1,.29,.09,11.),
           ("train_right_terminal",1,24.3,-.31,-.10,13.))
EVALUATE = (("independent_center",3,6.05,0.,0.,90.),
            ("independent_left",3,10.4,.26,.065,15.),
            ("independent_right",3,16.2,-.26,-.065,15.))


class MonitoredCapture(Capture):
    def __init__(self):
        super().__init__()
        self.physics = PhysicsMonitor()
        self.create_subscription(String,"/agri/physics",self.physics.receive,20)


def tracked(wp, p):
    obj = SimpleNamespace(wps=wp, stop_prob=p, use_goal=False, _goal_dist=lambda: None, args=CONSTRAINTS)
    return tuple(map(float,QwenPolicy._waypoint_cmd(obj)))


def rollout(node, encoder, model, arm, case, root):
    name, lane, x0, offset, yaw0, budget = case
    center = ROWS[lane]
    start_target = (x0, center+offset, yaw0)
    node.place(start_target)
    node.wait_for(lambda: node.physics.count(SCENE,stamp(node.odom)) is not None)
    contact_start = node.physics.count(SCENE,stamp(node.odom))
    start_stamp = stamp(node.odom)
    actual_start = pose(node.odom)
    last = start_stamp
    pub = node.create_publisher(Twist,"/cmd_vel",10)
    lock = stop_count = None
    streak = 0
    contact = False
    reason = "time_budget"
    deadline = time.monotonic() + max(160, budget*12)
    trace = []
    labels = []
    phases = []
    handoff = None
    cpname = root/f"{arm}_{name}.h5"
    print(f"开始 {arm}/{name} 起点 {actual_start}",flush=True)
    try:
        with h5py.File(cpname,"x") as archive:
            archive.attrs.update(arm=arm, scene=SCENE, instruction=PROMPT,
                                 case=json.dumps(case), actual_start=actual_start)
            recorder = Recorder(archive)
            while time.monotonic() < deadline:
                try:
                    img, scan, odom = node.capture(last)
                except RuntimeError:
                    reason = "observation_timeout"
                    break
                now = stamp(odom)
                elapsed = now-start_stamp
                last = max(stamp(img),stamp(scan)) + .092
                x,y,h = pose(odom)
                twist = odom.twist.twist
                v = float(twist.linear.x)
                if node.count_publishers("/cmd_vel")!=1:
                    reason = "publisher_conflict"
                    break
                count = node.physics.count(SCENE,now)
                if count is not None and count != contact_start:
                    reason, contact = "physx_contact", True
                    trace.append((elapsed,x,y,h,v,twist.angular.z))
                    break
                if count is None:
                    reason = "physics_stream_lost"
                    break
                ranges=np.asarray(scan.ranges,dtype=np.float32)
                angles=scan.angle_min+np.arange(len(ranges))*scan.angle_increment
                front = ranges[np.isfinite(ranges) & (ranges>.05) & (abs(angles)<math.radians(20))]
                front_min = float(front.min()) if front.size else None
                if front_min is not None and front_min < .35:
                    reason = "lidar_safety"
                    trace.append((elapsed,x,y,h,v,twist.angular.z))
                    break
                if arm!="collect" and x>END+.65:
                    reason = "headland_overshoot"
                    trace.append((elapsed,x,y,h,v,twist.angular.z))
                    break
                if abs(y-center) > 1.15 or abs(h)>1.0:
                    reason = "left_straight_envelope"
                    trace.append((elapsed,x,y,h,v,twist.angular.z))
                    break
                estimate, target_mode, target_stop = label(x,y,h,v,center,END)
                if arm=="collect" and handoff is None and (abs(estimate[0])>=.44 or abs(estimate[1])>=.24):
                    handoff = elapsed
                if handoff is not None and elapsed-handoff>=3.2:
                    reason = "expert_recovery_window_end"
                    break
                if lock is not None and elapsed-lock>=2.6:
                    reason = "learned_stop"
                    break
                if elapsed>=budget:
                    reason = "time_budget"
                    break
                image=np.frombuffer(img.data,dtype=np.uint8).reshape(img.height,img.step)[:, :img.width*3]
                image=image.reshape(img.height,img.width,3)
                mode = None
                probs = None
                gaps = None
                all_paths = None
                logits = None
                geometry = None
                point = None
                frame_owner = "policy"
                raw = (0.,0.)
                if lock is not None:
                    frame_owner = "latched_zero"
                elif handoff is not None:
                    frame_owner = "expert"
                    p = paths_from_geometry(torch.tensor([estimate])).numpy()[0,target_mode]
                    raw = tracked(p,float(target_stop))
                    if target_stop:
                        raw = (0.,0.)
                    point = waypoint_lookahead(p,.7)[0].tolist()
                else:
                    vision=visual_summary(encoder.encode(Image.fromarray(image),PROMPT).numpy())
                    sensors=np.r_[scan_input(ranges,scan.angle_min,scan.angle_increment),v].astype(np.float32)
                    with torch.inference_mode():
                        paths, rank, stop, geo = model(torch.from_numpy(vision)[None].cuda(),
                                                        torch.from_numpy(sensors)[None].cuda())
                    all_paths = paths[0].cpu().numpy()
                    logits = rank[0].cpu().tolist()
                    probs = float(stop[0].sigmoid())
                    geometry = geo[0].cpu().tolist()
                    mode,gaps = select_path(all_paths,logits,ranges,scan.angle_min,scan.angle_increment)
                    if arm == "collect" and abs(estimate[0])<.72 and abs(estimate[1])<.44:
                        labels.append((vision,sensors,estimate,target_mode,target_stop))
                    streak = streak+1 if probs >= .5 and elapsed>=.5 else 0
                    if streak>=3:
                        lock = elapsed
                        stop_count = [elapsed,x,y,h]
                    elif mode is None:
                        reason = "no_feasible_candidate"
                    else:
                        point=waypoint_lookahead(all_paths[mode],.7)[0].tolist()
                        raw=tracked(all_paths[mode],probs)
                msg = Twist()
                msg.linear.x, msg.angular.z = raw
                pub.publish(msg)
                trace.append((elapsed,x,y,h,v,twist.angular.z))
                phases.append(frame_owner)
                recorder.add(image,ranges,{"sim_s":elapsed,"stamp":now,"rgb_stamp":stamp(img),
                   "scan_stamp":stamp(scan),"pose":[x,y,h],"speed":v,"command":raw,"owner":frame_owner,
                   "geometry_prediction":geometry,"stop_probability":probs,"rank_logits":logits,
                   "candidate_clearance_m":gaps,"candidate_index":mode,"tracking_point":point,
                   "waypoints":all_paths.tolist() if all_paths is not None else None,
                   "teacher_geometry":estimate if arm=="collect" else None,
                   "front_min":front_min})
                if reason=="no_feasible_candidate":
                    break
            else:
                reason="wall_timeout"
            if not trace:
                raise RuntimeError(f"{name} 未录得有效里程计")
            a=np.asarray(trace)
            settling = 0.
            final_stamp=a[-1,0]
            for t,x,y,h,v,w in a[::-1]:
                if math.hypot(x-END,y-center)>.3 or abs(h)>math.radians(15) or abs(v)>.05 or abs(w)>.08:
                    break
                settling=float(final_stamp-t)
            result={"name":name,"arm":arm,"lane":lane,"target_spawn":start_target,
                    "actual_spawn":actual_start,"trace":str(cpname),"reason":reason,
                    "physx_obstacle_contact":contact,"has_independent_lane":lane==3,
                    "time_budget_sim_s":budget,"duration_sim_s":float(a[-1,0]),
                    "advance_m":float(a[:,1].max()-actual_start[0]),
                    "mean_abs_cte_m":float(abs(a[:,2]-center).mean()),
                    "max_abs_cte_m":float(abs(a[:,2]-center).max()),
                    "max_abs_heading_deg":float(abs(np.degrees(a[:,3])).max()),
                    "final_goal_distance_m":float(math.hypot(a[-1,1]-END,a[-1,2]-center)),
                    "full_task_success":reason=="learned_stop" and settling>=1.,
                    "learned_stop_pose":stop_count,"terminal_hold_s":settling,"handed_off_at_s":handoff,
                    "model_state_labels":len(labels),"teacher_stop_positive":sum(row[-1] for row in labels),
                    "policy_capture_frames":phases.count("policy"),"expert_capture_frames":phases.count("expert")}
            archive.attrs["result"] = json.dumps(result,allow_nan=False)
        np.savetxt(cpname.with_suffix(".csv"),a,delimiter=",",header="sim_s,x,y,yaw,v,w",comments="")
        cpname.with_suffix(".json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        print(result,flush=True)
        return labels
    finally:
        pub.publish(Twist())
        node.destroy_publisher(pub)


def main(args):
    # Live bridge already belongs to this scene. Refuse competing controllers.
    assert os.environ.get("ROS_DOMAIN_ID") == "43"
    rclpy.init()
    node=MonitoredCapture()
    try:
        node.wait_for(lambda: node.odom is not None and node.scan is not None and node.rgb
                      and node.physics.sample is not None)
        if (node.count_publishers("/cmd_vel") or node.reset.get_subscription_count()!=1
            or any(node.count_publishers(topic)!=1 for topic in
                   ("/odom","/scan","/camera/color/image_raw","/agri/physics"))
            or node.physics.sample["scene_id"]!=SCENE):
            raise RuntimeError("直播域已有控制者或仿真场景不匹配")
        encoder=Qwen3VLBackbone(pooling="spatial",pool_grid=8)
        model=CandidateHead().cuda().eval()
        model.load_state_dict(torch.load(args.root/f'{"bc" if args.arm=="collect" else args.arm}.pt',
                                         map_location="cpu",weights_only=True)["state_dict"])
        torch.set_num_threads(4)
        labels=[]
        cases = COLLECT if args.arm=="collect" else EVALUATE
        if args.case:
            names = set(args.case)
            if not names <= {case[0] for case in cases}:
                raise ValueError("回合名与当前阶段不匹配")
            cases = [case for case in cases if case[0] in names]
        for case in cases:
            labels.extend(rollout(node,encoder,model,args.arm,case,args.root))
        if args.arm=="collect":
            if not labels:
                raise RuntimeError("没有可用的模型访问状态")
            save_rows(args.root/"dagger.npz",labels)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=("collect","dagger","matched"))
    p.add_argument("--case", action="append", help="只运行指定回合，可重复")
    main(p.parse_args())
