#!/usr/bin/env python3
"""
Script helper để chạy training SAC + VAE CARLA với các tùy chọn khác nhau
"""

import os
import sys
import subprocess
import argparse

def main():
    parser = argparse.ArgumentParser(description="Helper script để chạy training SAC + VAE CARLA")
    
    # Training options
    parser.add_argument("--mode", type=str, default="normal", 
                       choices=["normal", "fast", "debug", "resume"],
                       help="Chế độ training: normal, fast, debug, resume")
    
    parser.add_argument("--carla_path", type=str, 
                       default="C:/Corsair profile/Carla-0.10.0-Win64-Shipping/CarlaUnreal.exe",  # Đường dẫn mặc định
                       help="Đường dẫn tới CarlaUE4.exe hoặc CarlaUnreal.exe")
    
    parser.add_argument("--checkpoint", type=str, default=None,
                       help="Đường dẫn checkpoint để resume (cho mode resume)")
    
    parser.add_argument("--timesteps", type=int, default=150000,
                       help="Tổng số timesteps cho training")
    
    parser.add_argument("--optimize", action="store_true",
                       help="Chạy hyperparameter optimization")
    
    args = parser.parse_args()
    
    # Kiểm tra file CARLA
    if not os.path.exists(args.carla_path):
        print(f"❌ Không tìm thấy CARLA tại: {args.carla_path}")
        print("💡 Hãy cập nhật đường dẫn --carla_path")
        return
    
    # Tạo command dựa trên mode
    cmd = ["python", "train_sac_carla.py"]
    
    # Thêm carla_path
    cmd.extend(["--carla_path", args.carla_path])
    
    # Thêm carla_args tùy theo mode
    if args.mode == "fast":
        cmd.extend(["--carla_args", "-windowed -ResX=1280 -ResY=720 -quality-level=Low"])
    elif args.mode == "debug":
        cmd.extend(["--carla_args", "-windowed -ResX=800 -ResY=600 -quality-level=Low -no-sound"])
    else:  # normal
        cmd.extend(["--carla_args", "-windowed -ResX=1920 -ResY=1080"])
    
    # Thêm timesteps
    cmd.extend(["--total_timesteps", str(args.timesteps)])
    
    # Thêm optimize nếu có
    if args.optimize:
        cmd.append("--optimize")
    
    # Thêm resume nếu có
    if args.mode == "resume" and args.checkpoint:
        cmd.extend(["--resume", args.checkpoint])
    elif args.mode == "resume" and not args.checkpoint:
        print("❌ Mode resume cần --checkpoint")
        return
    
    # Thêm AMP và gradient clipping
    cmd.extend(["--use_amp", "--max_grad_norm", "1.0"])
    
    print("🚀 Bắt đầu training SAC + VAE CARLA")
    print(f"📁 Mode: {args.mode}")
    print(f"🎮 CARLA: {args.carla_path}")
    print(f"⏱️  Timesteps: {args.timesteps}")
    print(f"🔧 Command: {' '.join(cmd)}")
    print("-" * 50)
    
    # Chạy training
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Lỗi khi chạy training: {e}")
    except KeyboardInterrupt:
        print("\n⏹️  Training bị dừng bởi user")

if __name__ == "__main__":
    main() 