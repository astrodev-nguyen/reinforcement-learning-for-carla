import os
import sys
import torch
import time
import subprocess
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from carla_env import CarlaEnv
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv

console = Console()

def check_carla_connection():
    """Kiểm tra xem CARLA server đã chạy chưa"""
    try:
        import carla
        client = carla.Client('localhost', 2000)
        client.set_timeout(5)
        client.get_world()
        return True
    except:
        return False

def start_carla_server():
    """Khởi động CARLA server"""
    if check_carla_connection():
        console.log("[green]CARLA server is already running![/green]")
        return True
        
    try:
        carla_path = "C:/Users/huyho/Documents/Carla0.9.15/CarlaUE4.exe"
        console.log(f"[yellow]Starting CARLA...[/yellow]")
        
        process = subprocess.Popen([
            carla_path,
            "-carla-map=Town07",
            "-windowed",
            "-ResX=1280",
            "-ResY=720", 
            "-quality-level=low",
            "-fps=30",
            "-carla-server",
            "-carla-port=2000",
            "-map=Town07"
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        console.log(f"[green]CARLA started![/green]")
        time.sleep(15)  # Đợi CARLA khởi động
        
        # Đợi CARLA sẵn sàng
        for i in range(20):
            if check_carla_connection():
                console.log(f"[green]CARLA ready![/green]")
                return True
            time.sleep(1)
        
        console.log(f"[red]CARLA not responding[/red]")
        return False
            
    except Exception as e:
        console.log(f"[red]Error starting CARLA: {e}[/red]")
        return False

# XÓA class MinimalCarlaEnv

def demo_minimal():
    """Demo với driver view (camera người lái)"""
    
    console.print("[bold blue]=== CARLA AGENT DEMO (DRIVER VIEW) ===[/bold blue]")
    
    # Khởi động CARLA
    if not start_carla_server():
        console.print("[red]Failed to start CARLA![/red]")
        return
    
    # Tìm checkpoint tốt nhất
    checkpoint_path = "C:/Users/huyho/Documents/REL301m_CARLA/Carla/checkpoints/best_progress_0.991.zip"
    if not os.path.exists(checkpoint_path):
        console.print(f"[red]Checkpoint not found: {checkpoint_path}[/red]")
        return
    
    console.print(f"[green]Using checkpoint: {checkpoint_path}[/green]")
    
    # Tạo environment với driver view
    def make_env():
        return CarlaEnv(
            num_npcs=0,              # Không có NPC
            frame_skip=4,
            visualize=True,          # BẬT camera
            fixed_delta_seconds=0.02,
            camera_width=160,        # Kích thước camera hợp lý
            camera_height=80,        # Kích thước camera hợp lý
            finetune_mode=False,
            town="Town07",
            vehicle="vehicle.tesla.model3"
        )
    
    env = DummyVecEnv([make_env])
    
    try:
        # Load model
        console.print("[yellow]Loading model...[/yellow]")
        model = SAC.load(checkpoint_path, env=env, device="cuda" if torch.cuda.is_available() else "cpu")
        console.print("[green]Model loaded![/green]")
        
        num_episodes = 3
        for ep in range(1, num_episodes + 1):
            console.print(f"[yellow]Starting demo episode {ep}/{num_episodes}...[/yellow]")
            obs = env.reset()
            total_reward = 0
            steps = 0
            max_progress = 0.0
            start_time = time.time()
            
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console
            ) as progress:
                task = progress.add_task("Running...", total=None)
                
                while True:
                    # Get action
                    action, _states = model.predict(obs, deterministic=True)
                    
                    # Take step
                    obs, reward, done, info = env.step(action)
                    
                    # Hiện driver view
                    env.envs[0].render()
                    
                    # Update tracking
                    total_reward += reward[0] if isinstance(reward, (list, tuple)) else reward
                    steps += 1
                    
                    # Get progress
                    if hasattr(env.envs[0], 'current_waypoint_index') and hasattr(env.envs[0], 'waypoints'):
                        current_progress = env.envs[0].current_waypoint_index / len(env.envs[0].waypoints)
                        max_progress = max(max_progress, current_progress)
                    
                    # Update progress bar
                    progress.update(task, description=f"Step {steps} - Progress: {max_progress:.3f} ({max_progress*100:.1f}%)")
                    
                    # Check if done
                    if done[0] if isinstance(done, (list, tuple)) else done:
                        break
                    
                    # Giới hạn thời gian tối đa (15 phút)
                    if time.time() - start_time > 900:  # 15 phút
                        console.print("[yellow]Time limit reached (15 minutes)[/yellow]")
                        break
                    
                    # Small delay
                    time.sleep(0.01)
            
            total_time = time.time() - start_time
            
            # Kết quả cho từng episode
            console.print(f"\n[bold cyan]=== DEMO RESULTS (Episode {ep}) ===[/bold cyan]")
            console.print(f"[green]Steps: {steps}[/green]")
            console.print(f"[green]Total Reward: {float(total_reward):.2f}[/green]")
            console.print(f"[green]Max Progress: {max_progress:.3f} ({max_progress*100:.1f}%)[/green]")
            console.print(f"[green]Total Time: {total_time:.1f}s[/green]")
            
            if max_progress >= 0.95:
                console.print("[bold green]🎯 SUCCESS: Reached destination![/bold green]")
            elif max_progress >= 0.8:
                console.print("[yellow]✅ GOOD: Made good progress![/yellow]")
            elif max_progress >= 0.5:
                console.print("[blue]🔄 DECENT: Made some progress[/blue]")
            else:
                console.print("[red]❌ POOR: Low progress[/red]")
            
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        import traceback
        console.print(f"[red]Traceback: {traceback.format_exc()}[/red]")
    finally:
        env.close()

if __name__ == "__main__":
    demo_minimal() 