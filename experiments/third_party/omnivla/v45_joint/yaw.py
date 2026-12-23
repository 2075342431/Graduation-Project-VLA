import h5py,numpy as np,json
for r in map(json.loads,open('manifest.jsonl')):
 with h5py.File(r['source']) as f:
    yaw=np.unwrap(f['odom_at_img'][:,2])
    np.save('labels/'+r['id']+'.yaw.npy',yaw-yaw[0])
