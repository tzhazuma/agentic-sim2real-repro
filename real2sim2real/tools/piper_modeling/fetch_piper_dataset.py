# -*- coding: utf-8 -*-
"""
从 SSH 服务器上的 LeRobot v2.1 PiPER 数据集目录抽取建模所需的小体积素材：
- 每个任务前若干条 episode 的顶视/腕部关键帧 JPG（在服务器本地用 ffmpeg 抽取，只传 JPG 不传整段视频）
- 对应 parquet 中每帧 timestamp 和关节角/动作，导出为紧凑 JSON（不依赖本地 pyarrow 也可在服务器用其自带环境转换）

凭据通过环境变量或命令行参数传入，不要把密码写进代码提交：
  export PIPER_SSH_HOST=10.19.127.168
  export PIPER_SSH_USER=fourdvlab
  export PIPER_SSH_PASS=' '    # 此处仅为示例写法，请使用你自己的密码或密钥
  python fetch_piper_dataset.py --remote-root /home/fourdvlab/projects/piper_lerobot_v21/datasets/piper --out ./piper_local

也可以用密钥认证（--key-file 或默认 ssh agent）。
"""
import argparse, json, os, posixpath, shlex

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--remote-root", default="/home/fourdvlab/projects/piper_lerobot_v21/datasets/piper")
    ap.add_argument("--host", default=os.environ.get("PIPER_SSH_HOST", "10.19.127.168"))
    ap.add_argument("--user", default=os.environ.get("PIPER_SSH_USER", "fourdvlab"))
    ap.add_argument("--password-env", default="PIPER_SSH_PASS", help="从哪个环境变量读 SSH 密码")
    ap.add_argument("--key-file", default=None)
    ap.add_argument("--episodes", type=int, nargs="*", default=[0], help="抽取哪些 episode（如 0 1）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import paramiko
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    kwargs = {"hostname": args.host, "username": args.user, "timeout": 20}
    if args.key_file:
        kwargs["key_filename"] = args.key_file
    else:
        pwd = os.environ.get(args.password_env)
        if pwd is None:
            raise SystemExit(f"请设置环境变量 {args.password_env} 或提供 --key-file")
        kwargs["password"] = pwd
    c.connect(**kwargs)

    cmd = f"ls -1 {shlex.quote(args.remote_root)}"
    _, stdout, stderr = c.exec_command(cmd, timeout=30)
    tasks = [ln.strip() for ln in stdout.read().decode().splitlines() if ln.strip() and not ln.startswith(".")]
    os.makedirs(args.out, exist_ok=True)
    sftp = c.open_sftp()

    for t in tasks:
        for ep_idx in args.episodes:
            ep = f"episode_{ep_idx:06d}"
            vdir = f"{args.remote_root}/{t}/videos/observation.images.top/chunk-000"
            vfile = f"{vdir}/{ep}.mp4"
            # verify video exists
            code = c.exec_command(f"test -f {shlex.quote(vfile)} && echo ok", timeout=15)[1].read().decode().strip()
            if code != "ok":
                continue
            meta_ep = f"{args.remote_root}/{t}/meta/episodes.jsonl"
            # get length from meta jsonl line containing episode_index
            py_cmd = f"""python3 -c "import json
for line in open('{meta_ep}'):
    d=json.loads(line)
    if d.get('episode_index')=={ep_idx}:
        print(d.get('length',600)); break
" """
            length = int(c.exec_command(py_cmd, timeout=15)[1].read().decode().strip() or "600")
            local_ep = os.path.join(args.out, f"{t}_{ep}")
            os.makedirs(local_ep, exist_ok=True)
            fracs = [("s0", 0.10), ("s1", 0.35), ("s2", 0.65), ("s3", 0.90)]
            remote_tmp = f"/tmp/piper_fetch_{t}_{ep}"
            c.exec_command(f"mkdir -p {remote_tmp}", timeout=10)
            for tag, frac in fracs:
                ts = frac * (length - 1) / 30.0
                # also wrist cams at s0
                for cam_name, short in [("observation.images.top", "top"), ("observation.images.wrist_a", "wA"), ("observation.images.wrist_b", "wB")]:
                    if cam_name != "observation.images.top" and tag != "s0":
                        continue
                    vp = f"{args.remote_root}/{t}/videos/{cam_name}/chunk-000/{ep}.mp4"
                    rp = f"{remote_tmp}/{short}_{tag}.jpg"
                    c.exec_command(f"ffmpeg -y -ss {ts:.3f} -i {shlex.quote(vp)} -frames:v 1 -q:v 2 {shlex.quote(rp)}", timeout=60)[1].read()
                    if c.exec_command(f"test -f {rp} && echo ok", timeout=10)[1].read().decode().strip() == "ok":
                        sftp.get(rp, os.path.join(local_ep, f"{short}_{tag}.jpg"))
            # also export joint states from parquet remotely if python has pyarrow, else pull parquet
            pq_local_dir = os.path.join(args.out, "parquets")
            os.makedirs(pq_local_dir, exist_ok=True)
            pq_remote = f"{args.remote_root}/{t}/data/chunk-000/{ep}.parquet"
            sftp.get(pq_remote, os.path.join(pq_local_dir, f"{t}_{ep_idx:06d}.parquet"))
            print(f"Fetched {t} {ep} (length={length}) -> {local_ep}", flush=True)
    c.close()

if __name__ == "__main__":
    main()
