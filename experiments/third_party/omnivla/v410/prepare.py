"""基于远端桥接生成本次专用的同步采集入口，原件只读。"""
from pathlib import Path
import os, hashlib
out=Path(os.environ["OUT"])
src=Path("scripts/step2_ros2_bridge.py").read_text()
assert hashlib.sha256(src.encode()).hexdigest()=="0be4653e843ddf5f283761e9b812c4022abd1d42e3a8f0b1db424edbfccdfc92"
src=src.replace("os.path.dirname(os.path.dirname(os.path.abspath(__file__)))",repr(str(Path.cwd())))
src=src.replace("if p0 is None or (cam_p - p0).norm() > 0.5:", "if True:  # 同步拍摄，关闭前相机姿态平滑")
src=src.replace('    if obstacles:', '''
    extra=json.loads((Path(os.environ["BASE"])/os.environ["L"]/"scene_input/colliders.json").read_text())
    obstacles += [path.replace("/World/","/World/envs/env_0/Orchard/",1) for path in extra
                  if not path.startswith(("/World/Obstacles/","/World/Ground/"))]
    if obstacles:''')
a=src.index("    t0 = time.perf_counter()",src.index('    def cast_ranges'))
b=src.index("    node.destroy_node()",a)
src=src[:a]+'''
    from batch import collect
    assert surround and contact_view is not None and pub_points is not None
    def reset(x,y,theta):
        p = (x,y,.44,0.,0.,math.sin(theta/2),math.cos(theta/2))
        robot.write_root_pose_to_sim(torch.tensor([p],device=sim.device,dtype=torch.float32))
        robot.write_root_velocity_to_sim(torch.zeros(1,6,device=sim.device))
    def step(v,w):
        nonlocal sim_step
        write_cmd(v,w)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(sim_dt)
        sim_step+=1
        force=contact_view.get_contact_force_matrix(dt=sim_dt).abs().amax().item()
        p=robot.data.root_pose_w.torch[0].cpu().numpy().copy()
        rot=quat_to_mat(p[3:])
        vel=rot.T @ robot.data.root_lin_vel_w.torch[0].cpu().numpy()
        return (sim_step*sim_dt,float(p[0]),float(p[1]),math.atan2(rot[1,0],rot[0,0]),
                float(vel[0]),float(robot.data.root_ang_vel_w.torch[0,2].item())),force,p,rot
    def capture(ep,t,p,rot,warm):
        sync_robot_usd(p[:3],tuple(float(x) for x in p[3:]))
        surround.follow(robot.data.root_pose_w.torch[0])
        follow_camera()
        for _ in range(5 if warm else 2):
            sim.render()
        ranges=cast_ranges(p[:3],rot,cloud_dirs)
        ep.add_scan(t,ranges[:beams])
        stamps=[]
        for name,cam in [('front',camera)]+[(k,item[0]) for k,item in surround.views.items()]:
            rgb=cam.data.output["rgb"].torch[0,:,:,:3].contiguous().cpu().numpy()
            m=Image()
            m.header=header(name,t)
            m.height,m.width=rgb.shape[:2]
            m.encoding='rgb8'
            m.step=m.width*3
            m.data=rgb.tobytes()
            stamps.append(m.header.stamp.sec+m.header.stamp.nanosec*1e-9)
            assert (ep.add_image(m) if name=='front' else ep.add_camera(name,m))
        return ranges,stamps+[t,t,t]
    collect(reset,step,capture,agri,Path(scene_dir),sim_dt,cloud_dirs,cloud_rings,
            (fx,fy,cx,cy,C.CAM_WIDTH,C.CAM_HEIGHT),scan_offset,cam_pos,cam_rot)
'''+src[b:]
src=src.replace("/Orchard/Obstacles/","/Orchard/Barriers/")
compile(src,"bridge.py","exec")
(out/"bridge.py").write_text(src)
