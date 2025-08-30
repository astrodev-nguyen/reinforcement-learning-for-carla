import os
import sys
import argparse
import gym
from gym.core import ObservationWrapper
import torch
import torch.nn as nn
import numpy as np
import subprocess
from typing import Union
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from rich.console import Console
import optuna
from stable_baselines3.common.logger import configure  
import serial
import time
import psutil

# THÊM: Environment variables để debug CUDA
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'  # Synchronous CUDA execution
os.environ['TORCH_USE_CUDA_DSA'] = '1'    # Enable device-side assertions

from carla_env import CustomSAC
from carla_env import CarlaEnv
from env.curriculum import CurriculumEnv
from auto_encoder.encoder import VariationalEncoder
from env.sensors import CameraSensor, CollisionSensor, LaneInvasionSensor
from models.features_extractor import VAEStateExtractor

# Add current directory to path for VAE import
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


console = Console()

# Giải phóng GPU memory trước khi train
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    # THÊM: Set CUDA memory fraction để tránh overflow
    torch.cuda.set_per_process_memory_fraction(0.8)  # Sử dụng 80% GPU memory
    # THÊM: Enable memory pool để tối ưu memory allocation
    torch.cuda.memory.set_per_process_memory_fraction(0.8)
    console.log(f"[green]CUDA memory management enabled: 80% memory limit[/green]")

# THÊM: Kiểm tra và khởi động CARLA server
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
    # Kiểm tra xem CARLA đã chạy chưa
    if check_carla_connection():
        console.log(f"[green]CARLA server is already running![/green]")
        return True
        
    try:
        # Chạy trực tiếp CARLA với đường dẫn cụ thể
        import subprocess
        import time
        
        carla_path = "C:/Users/huyho/Documents/Carla0.9.15/CarlaUE4.exe"
        console.log(f"[yellow]Starting CARLA directly from: {carla_path}[/yellow]")
        
        # Chạy CARLA với các tham số tối ưu cho training
        process = subprocess.Popen([
            carla_path,
            "-carla-map=Town02",
            "-windowed",
            "-ResX=1280",
            "-ResY=720", 
            "-quality-level=low",
            "-benchmark",
            "-fps=60",
            "-carla-server",
            "-carla-port=2000",
            "-map=Town02",  # Thêm tham số map thứ 2 để đảm bảo
            "-force-map-reload"  # Force reload map
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        console.log(f"[green]CARLA process started with PID: {process.pid}[/green]")
        console.log(f"[yellow]Waiting for CARLA to initialize...[/yellow]")
        
        # Đợi một chút để CARLA khởi động
        time.sleep(20)  # Tăng thời gian chờ vì có thêm các tham số
        
        # Kiểm tra xem process còn chạy không
        if process.poll() is None:
            console.log(f"[green]CARLA is running successfully![/green]")
            
            # Thêm retry logic để đợi CARLA sẵn sàng
            console.log(f"[yellow]Waiting for CARLA to be ready...[/yellow]")
            for i in range(45):  # Tăng thời gian chờ lên 45 giây
                if check_carla_connection():
                    console.log(f"[green]CARLA is ready for connection![/green]")
                    return True
                time.sleep(1)
                if i % 5 == 0:
                    console.log(f"[yellow]Still waiting... ({i+1}/45)[/yellow]")
            
            console.log(f"[red]CARLA started but not responding to connections[/red]")
            return False
        else:
            stdout, stderr = process.communicate()
            console.log(f"[red]CARLA failed to start:[/red]")
            console.log(f"[red]STDOUT: {stdout.decode()}[/red]")
            console.log(f"[red]STDERR: {stderr.decode()}[/red]")
            return False
            
    except FileNotFoundError:
        console.log(f"[red]CARLA executable not found at: {carla_path}[/red]")
        console.log(f"[yellow]Please check if the path is correct.[/yellow]")
        return False
    except Exception as e:
        console.log(f"[red]Error starting CARLA: {e}[/red]")
        return False

# Khởi động CARLA trước khi tạo environment
if not start_carla_server():
    console.log(f"[red]Failed to start CARLA server. Please start manually.[/red]")
    console.log(f"[yellow]Manual command: CarlaUE4.exe -carla-map=Town07 -map=Town07 -windowed -ResX=1280 -ResY=720 -quality-level=low -benchmark -fps=60 -force-map-reload -carla-server -carla-port=2000[/yellow]")
    exit(1)

# NEW: Configure a logger that outputs to stdout, CSV, and tensorboard.

new_logger = configure("./sac_tensorboard/", ["stdout", "csv", "tensorboard"])



from stable_baselines3.common.callbacks import BaseCallback



class EntropyLoggingCallback(BaseCallback):

    def __init__(self, log_interval: int = 1000, verbose: int = 1):

        super(EntropyLoggingCallback, self).__init__(verbose)

        self.log_interval = log_interval



    def _on_step(self) -> bool:

        if self.n_calls % self.log_interval == 0:

            # Directly access the entropy coefficient from the model.

            if hasattr(self.model, 'log_ent_coef') and getattr(self.model, 'log_ent_coef', None) is not None:

                current_ent_coef = torch.exp(getattr(self.model, 'log_ent_coef')).item()

                print(f"[INFO] Step {self.n_calls}: Entropy Coefficient = {current_ent_coef}")

            else:

                print(f"[INFO] Step {self.n_calls}: Entropy Coefficient not available")

        return True





# --- Define a Residual Block for the CNN ---

class ResidualBlock(nn.Module):

    def __init__(self, channels: int):

        super(ResidualBlock, self).__init__()

        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

        self.relu = nn.ReLU(inplace=True)

        

    def forward(self, x):

        residual = x

        out = self.relu(self.conv1(x))

        out = self.conv2(out)

        return self.relu(out + residual)



# --- Enhanced Feature Extractor with Attention Fusion ---

class CombinedExtractor(BaseFeaturesExtractor):

    def __init__(self, observation_space, features_dim: int = 100, vae_path=None):

        super().__init__(observation_space, features_dim)
        
        latent_dim = 95
        self.vae_encoder = VariationalEncoder(latent_dim)
        if vae_path is not None:
            self.vae_encoder.load()
        
        # Luôn sử dụng GPU cho tất cả model
        if torch.cuda.is_available():
            self.vae_encoder = self.vae_encoder.cuda()
            self.vae_encoder = self.vae_encoder.half()  # Sử dụng FP16
        else:
            raise RuntimeError("GPU is required but not available!")

        
        self.vae_encoder.eval()
        for param in self.vae_encoder.parameters():
            param.requires_grad = False

        # MLP cho state vector (5 chiều)
        state_dim = getattr(observation_space, 'spaces', {}).get("state", None)
        if state_dim is not None:
            state_dim = state_dim.shape[0]
        else:
            state_dim = 5
        self.state_mlp = nn.Identity()

        # Final MLP
        self.combined_mlp = nn.Sequential(
            nn.Linear(latent_dim + state_dim, features_dim),
            nn.ReLU()
        )

    def forward(self, observations):
        # Chuẩn hóa ảnh
        image = observations["image"]
        if image.ndim == 4 and image.shape[1] == 3:
            image = image.float() / 255.0
        else:
            image = image.permute(0, 3, 1, 2).float() / 255.0
        
        # Đảm bảo tất cả tensor đều trên GPU
        image = image.cuda()
        
        with torch.no_grad():
            z = self.vae_encoder(image)
        
        # Đảm bảo state tensor cùng dtype với model
        state = observations["state"].float()
        state = state.cuda()
        state = self.state_mlp(state)
        
        # Đảm bảo combined tensor cùng dtype với final MLP
        combined = torch.cat([z, state], dim=1)
        dtype = next(self.combined_mlp.parameters()).dtype
        device = next(self.combined_mlp.parameters()).device
        combined = combined.to(device=device, dtype=dtype)
        
        return self.combined_mlp(combined)



def make_env(visualize=True, finetune_mode=False, town="Town07", vehicle="vehicle.tesla.model3"):
    def _init():
        base_env = CarlaEnv(
            num_npcs=1,  # Tăng từ 1 lên 3 NPC
            frame_skip=12,  # Giảm từ 12 xuống 4 để mượt hơn
            visualize=True,
            fixed_delta_seconds=0.05,  # Tăng FPS từ 20 lên 50
            camera_width=160,
            camera_height=80,
            finetune_mode=finetune_mode,  # Thêm finetune mode
            town=town,  # Thêm town parameter
            vehicle=vehicle  # Thêm vehicle parameter
        )

        env = CurriculumEnv(base_env, max_level=3)
        
        # Test observation format
        try:
            obs = env.reset()
            # XÓA CÁC LỆNH PRINT DEBUG
            pass
        except Exception as e:
            pass
        
        return env

    return _init



# Callback chuẩn, lưu checkpoint theo số steps
checkpoint_callback = CheckpointCallback(
    save_freq=5000,
    save_path='./checkpoints/',
    name_prefix='sac_carla',
    save_replay_buffer=True  # Nếu model hỗ trợ
)



class OverwriteCheckpointCallback(BaseCallback):
    def __init__(self, save_path, save_freq=20000, verbose=0):
        super().__init__(verbose)
        self.save_path = save_path
        self.save_freq = save_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            self.model.save(self.save_path)
            # Save replay buffer nếu có
            if hasattr(self.model, 'save_replay_buffer'):
                buffer_path = self.save_path.replace('.zip', '_replay_buffer.pkl')
                self.model.save_replay_buffer(buffer_path)
            # XÓA print debug khi save replay buffer và checkpoint
        return True


class BestProgressCheckpointCallback(BaseCallback):
    """Callback để save model tốt nhất dựa trên progress (waypoint completion)"""
    def __init__(self, save_dir="./checkpoints/", min_improvement=0.01, verbose=1):
        super().__init__(verbose)
        self.save_dir = save_dir
        self.min_improvement = min_improvement  # Cải thiện tối thiểu để save (1%)
        self.best_progress = 0.0  # Progress tốt nhất hiện tại
        self.best_progress_step = 0  # Step khi đạt progress tốt nhất
        self.last_save_step = 0  # Step cuối cùng save
        
        # Tạo thư mục nếu chưa có
        os.makedirs(save_dir, exist_ok=True)
        
        # Load best progress từ file nếu có
        self.progress_file = os.path.join(save_dir, "best_progress.txt")
        self._load_best_progress()
        
        console.log(f"[cyan]BestProgressCheckpointCallback initialized with best_progress={self.best_progress:.3f}[/cyan]")

    def _load_best_progress(self):
        """Load best progress từ file"""
        try:
            if os.path.exists(self.progress_file):
                with open(self.progress_file, 'r') as f:
                    data = f.read().strip().split(',')
                    if len(data) >= 2:
                        self.best_progress = float(data[0])
                        self.best_progress_step = int(data[1])
                        console.log(f"[green]Loaded best progress: {self.best_progress:.3f} at step {self.best_progress_step}[/green]")
        except Exception as e:
            console.log(f"[yellow]Could not load best progress: {e}[/yellow]")

    def _save_best_progress(self):
        """Save best progress vào file"""
        try:
            with open(self.progress_file, 'w') as f:
                f.write(f"{self.best_progress:.6f},{self.best_progress_step}")
        except Exception as e:
            console.log(f"[red]Could not save best progress: {e}[/red]")

    def _on_step(self) -> bool:
        # Kiểm tra progress từ environment
        if hasattr(self.training_env, 'envs') and len(self.training_env.envs) > 0:
            env = self.training_env.envs[0]
            
            # Tính progress hiện tại
            current_progress = 0.0
            if hasattr(env, 'current_waypoint_index') and hasattr(env, 'waypoints'):
                current_progress = env.current_waypoint_index / len(env.waypoints)
            
            # Kiểm tra xem có cải thiện không
            if current_progress > self.best_progress + self.min_improvement:
                old_best = self.best_progress
                self.best_progress = current_progress
                self.best_progress_step = self.n_calls
                
                # Save model tốt nhất
                best_model_path = os.path.join(self.save_dir, f"best_progress_{current_progress:.3f}.zip")
                best_buffer_path = os.path.join(self.save_dir, f"best_progress_{current_progress:.3f}_replay_buffer.pkl")
                
                try:
                    # Save model
                    self.model.save(best_model_path)
                    
                    # Save replay buffer nếu có
                    if hasattr(self.model, 'save_replay_buffer'):
                        self.model.save_replay_buffer(best_buffer_path)
                    
                    # Save best progress
                    self._save_best_progress()
                    
                    # Log thông tin
                    improvement = current_progress - old_best
                    console.log(f"[bold green]🏆 NEW BEST PROGRESS! 🏆[/bold green]")
                    console.log(f"[green]Progress: {old_best:.3f} → {current_progress:.3f} (+{improvement:.3f})[/green]")
                    console.log(f"[green]Step: {self.n_calls:,}[/green]")
                    console.log(f"[green]Saved to: {best_model_path}[/green]")
                    
                    # Xóa model cũ nếu có quá nhiều
                    self._cleanup_old_models()
                    
                except Exception as e:
                    console.log(f"[red]Failed to save best progress model: {e}[/red]")
                    # Khôi phục best progress cũ
                    self.best_progress = old_best
                    self.best_progress_step = self.last_save_step
            
            # Log progress mỗi 10000 steps
            if self.n_calls % 10000 == 0:
                console.log(f"[cyan]Current progress: {current_progress:.3f}, Best: {self.best_progress:.3f}[/cyan]")
        
        return True
    
    def _cleanup_old_models(self):
        """Xóa các model cũ để tiết kiệm dung lượng"""
        try:
            # Giữ lại 5 model tốt nhất
            best_files = []
            for file in os.listdir(self.save_dir):
                if file.startswith("best_progress_") and file.endswith(".zip"):
                    try:
                        progress = float(file.replace("best_progress_", "").replace(".zip", ""))
                        best_files.append((progress, file))
                    except:
                        continue
            
            # Sắp xếp theo progress giảm dần
            best_files.sort(key=lambda x: x[0], reverse=True)
            
            # Xóa các file cũ (giữ lại 5 file tốt nhất)
            for progress, filename in best_files[5:]:
                filepath = os.path.join(self.save_dir, filename)
                buffer_filepath = filepath.replace(".zip", "_replay_buffer.pkl")
                
                try:
                    os.remove(filepath)
                    if os.path.exists(buffer_filepath):
                        os.remove(buffer_filepath)
                    console.log(f"[yellow]Cleaned up old model: {filename} (progress: {progress:.3f})[/yellow]")
                except Exception as e:
                    console.log(f"[red]Failed to cleanup {filename}: {e}[/red]")
                    
        except Exception as e:
            console.log(f"[red]Cleanup error: {e}[/red]")


class CompletionCheckpointCallback(BaseCallback):
    """Callback để save checkpoint mỗi khi agent về đích (hoàn thành route)"""
    def __init__(self, save_dir="./checkpoints/", verbose=1):
        super().__init__(verbose)
        self.save_dir = save_dir
        self.completion_count = 0
        self.last_completion_step = 0
        self.min_completion_interval = 5000  # Tối thiểu 5000 steps giữa các completion
        
        # Tạo thư mục nếu chưa có
        os.makedirs(save_dir, exist_ok=True)
        
        console.log(f"[cyan]CompletionCheckpointCallback initialized[/cyan]")

    def _on_step(self) -> bool:
        # Kiểm tra completion từ environment
        if hasattr(self.training_env, 'envs') and len(self.training_env.envs) > 0:
            env = self.training_env.envs[0]
            
            # Kiểm tra xem có hoàn thành route không
            if hasattr(env, 'current_waypoint_index') and hasattr(env, 'waypoints'):
                current_progress = env.current_waypoint_index / len(env.waypoints)
                
                # Nếu hoàn thành route (progress >= 0.99) và đã qua đủ thời gian
                if (current_progress >= 0.99 and 
                    self.n_calls > self.last_completion_step + self.min_completion_interval):
                    
                    self.completion_count += 1
                    self.last_completion_step = self.n_calls
                    
                    # Save completion checkpoint
                    completion_model_path = os.path.join(
                        self.save_dir, 
                        f"completion_{self.completion_count}_step_{self.n_calls}.zip"
                    )
                    completion_buffer_path = os.path.join(
                        self.save_dir, 
                        f"completion_{self.completion_count}_step_{self.n_calls}_replay_buffer.pkl"
                    )
                    
                    try:
                        # Save model
                        self.model.save(completion_model_path)
                        
                        # Save replay buffer nếu có
                        if hasattr(self.model, 'save_replay_buffer'):
                            self.model.save_replay_buffer(completion_buffer_path)
                        
                        # Log thông tin
                        console.log(f"[bold green]🎯 ROUTE COMPLETION! 🎯[/bold green]")
                        console.log(f"[green]Completion #{self.completion_count} at step {self.n_calls:,}[/green]")
                        console.log(f"[green]Progress: {current_progress:.3f}[/green]")
                        console.log(f"[green]Saved to: {completion_model_path}[/green]")
                        
                        # Thêm thông tin về episode
                        if hasattr(env, 'episode_count'):
                            console.log(f"[green]Episode: {env.episode_count}[/green]")
                        
                        # Thêm thông tin về reward
                        if hasattr(env, 'episode_reward'):
                            console.log(f"[green]Episode reward: {env.episode_reward:.2f}[/green]")
                        
                    except Exception as e:
                        console.log(f"[red]Failed to save completion checkpoint: {e}[/red]")
        
        return True


def objective(trial):

    lr = 2e-4

    batch_size = trial.suggest_categorical('batch_size', [512])

    tau = 0.002191

    

    policy_kwargs = dict(

        features_extractor_class=CombinedExtractor,

        features_extractor_kwargs=dict(features_dim=512),  # Giảm features_dim

        net_arch=dict(pi=[512, 512], qf=[512, 512]),  # Giảm network size

        normalize_images=False  # Tắt VecTransposeImage

    )

    # Create environment
    env = DummyVecEnv([make_env() for _ in range(1)])  # type: ignore
    
    # Đảm bảo tất cả model chạy trên GPU
    if not torch.cuda.is_available():
        raise RuntimeError("GPU is required but not available!")
        
    model = CustomSAC(
        "MultiInputPolicy",
        env,
        verbose=1,
        tensorboard_log="./sac_tensorboard/",
        device="cuda",
        learning_rate=lr,
        buffer_size=10000,  # Tăng buffer size để ổn định hơn
        learning_starts=100,  # Tăng learning starts
        batch_size=batch_size,
        tau=tau,
        ent_coef="auto",  # Tự động điều chỉnh entropy
        policy_kwargs=policy_kwargs,
        train_freq=(1, "step"),  # Train mỗi step
        gradient_steps=1,  # 1 gradient step per update
        target_entropy="auto"  # Tự động điều chỉnh target entropy
    )



    # Train for a short trial.

    model.learn(total_timesteps=10000)

    # Evaluate performance over 1000 steps.

    rewards = []

    obs = env.reset()   

    for _ in range(1000):

        action, _ = model.predict(obs, deterministic=True)  # type: ignore

        obs, reward, done, _ = env.step(action)

        rewards.append(reward)

        if done:

            obs = env.reset()

    avg_reward = float(np.mean(rewards))

    return avg_reward



if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Train SAC on CARLA environment with advanced features")

    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint/model file to resume training from")

    parser.add_argument("--total_timesteps", type=int, default=2000000, help="Total timesteps for training")

    parser.add_argument("--optimize", action="store_true", help="Run hyperparameter optimization before training")

    parser.add_argument("--use_amp", action="store_true", default=True, help="Enable AMP (Automatic Mixed Precision)")

    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Maximum gradient norm for clipping")

    parser.add_argument("--carla_path", type=str, default="C:/Corsair profile/CarlaUnreal/CarlaUE4.exe", help="Đường dẫn tới file CarlaUE4.exe")

    parser.add_argument("--carla_args", type=str, default="-carla-map=Town07 -map=Town07 -windowed -ResX=1280 -ResY=720 -quality-level=low -benchmark -fps=60 -force-map-reload", help="Tham số cho Carla simulator")
    parser.add_argument("--force_map_reload", action="store_true", help="Force reload map khi khởi động CARLA")
    parser.add_argument("--vehicle", type=str, default="vehicle.tesla.model3", help="Vehicle blueprint để sử dụng (ví dụ: vehicle.tesla.model3)")
    parser.add_argument("--vae_path", type=str, default="./auto_encoder/model/var_encoder_model.pth", help="Path to pretrained VAE model")
    parser.add_argument("--visualize", action="store_true", default=False, help="Enable visualization during training")
    parser.add_argument("--finetune_mode", action="store_true", default=False, help="Enable finetune mode with random spawn points")
    parser.add_argument("--town", type=str, default="Town07", choices=["Town02", "Town07"], help="Town to use for training")
    parser.add_argument("--curriculum", action="store_true", help="Enable curriculum learning (fixed -> finetune)")
    parser.add_argument("--fixed_timesteps", type=int, default=50000, help="Timesteps for fixed training (curriculum mode)")
    parser.add_argument("--finetune_timesteps", type=int, default=50000, help="Timesteps for finetune training (curriculum mode)")


    args = parser.parse_args()



    def is_carla_running(exe_name="CarlaUnreal.exe"):
        for proc in psutil.process_iter(['name']):
            try:
                if proc.info['name'] and exe_name.lower() in proc.info['name'].lower():
                    return True
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return False

    # Sử dụng tham số từ command line hoặc default
    carla_path = args.carla_path
    carla_args = args.carla_args
    
    exe_name = os.path.basename(carla_path)
    if is_carla_running(exe_name):
        console.log(f"[yellow]{exe_name} đã chạy, không mở lại![/yellow]")
    else:
        console.log(f"[yellow]Đang khởi động CARLA simulator từ: {carla_path}[/yellow]")
        console.log(f"[yellow]Với tham số: {carla_args}[/yellow]")
        try:
            import shlex
            cmd = [carla_path] + shlex.split(carla_args) + ["-carla-server", "-carla-port=2000"]
            console.log(f"[cyan]Full command: {' '.join(cmd)}[/cyan]")
            subprocess.Popen(cmd, shell=True)
            time.sleep(15)  # Tăng thời gian chờ
        except Exception as e:
            console.log(f"[red]Không thể khởi động CARLA simulator: {e}[/red]")
            sys.exit(1)



    if args.optimize:

        console.log("[bold yellow]Starting hyperparameter optimization...[/bold yellow]")

        study = optuna.create_study(direction='maximize')

        study.optimize(objective, n_trials=10)

        best_params = study.best_trial.params

        console.log(f"[bold green]Best hyperparameters: {best_params}[/bold green]")

        learning_rate = best_params['learning_rate']

        batch_size = best_params['batch_size']

        tau = best_params['tau']

    else:

        learning_rate = 5e-5  # Giảm learning rate từ 2e-4 xuống 5e-5

        batch_size = 512

        tau = 0.004



    console.rule("[bold green]Starting Training")
    
    # Đảm bảo tất cả model chạy trên GPU
    if not torch.cuda.is_available():
        raise RuntimeError("GPU is required but not available!")
        console.log(f"[green]GPU available: {torch.cuda.get_device_name(0)}[/green]")

    if args.curriculum:
        console.log("[bold yellow]=== CURRICULUM LEARNING MODE ===[/bold yellow]")
        console.log(f"[cyan]Town: {args.town}[/cyan]")
        console.log(f"[cyan]Fixed training: {args.fixed_timesteps:,} timesteps[/cyan]")
        console.log(f"[cyan]Finetune training: {args.finetune_timesteps:,} timesteps[/cyan]")
        
        # Giai đoạn 1: Fixed Training
        console.log("[bold green]=== PHASE 1: FIXED TRAINING ===[/bold green]")
        console.log(f"[green]Training with fixed spawn points and routes on {args.town}[/green]")
        
        try:
            # Tạo environment với fixed mode
            env = DummyVecEnv([make_env(visualize=args.visualize, finetune_mode=False, town=args.town, vehicle=args.vehicle) for _ in range(1)])  # type: ignore
            
            # Chạy fixed training
            start_time = time.time()
            result = objective({
                'learning_rate': learning_rate,
                'batch_size': batch_size,
                'total_timesteps': args.fixed_timesteps
            })
            fixed_time = time.time() - start_time
            
            console.log(f"[green]Fixed training completed in {fixed_time:.1f} seconds[/green]")
            console.log(f"[green]Result: {result}[/green]")
            
        except Exception as e:
            console.log(f"[red]Fixed training failed: {e}[/red]")
            sys.exit(1)
        
        # Giai đoạn 2: Finetune Training
        console.log("[bold yellow]=== PHASE 2: FINETUNE TRAINING ===[/bold yellow]")
        console.log(f"[yellow]Finetuning with random spawn points on {args.town}[/yellow]")
        
        try:
            # Tạo environment với finetune mode
            env = DummyVecEnv([make_env(visualize=args.visualize, finetune_mode=True, town=args.town, vehicle=args.vehicle) for _ in range(1)])  # type: ignore
            
            # Chạy finetune training với learning rate thấp hơn
            start_time = time.time()
            result = objective({
                'learning_rate': learning_rate * 0.1,  # Giảm learning rate cho finetune
                'batch_size': batch_size,
                'total_timesteps': args.finetune_timesteps
            })
            finetune_time = time.time() - start_time
            
            console.log(f"[yellow]Finetune training completed in {finetune_time:.1f} seconds[/yellow]")
            console.log(f"[yellow]Result: {result}[/yellow]")
            
        except Exception as e:
            console.log(f"[red]Finetune training failed: {e}[/red]")
            sys.exit(1)
        
        # Summary
        total_time = fixed_time + finetune_time
        console.log("[bold green]=== CURRICULUM LEARNING COMPLETED ===[/bold green]")
        console.log(f"[green]Total time: {total_time:.1f} seconds[/green]")
        console.log(f"[green]Fixed phase: {fixed_time:.1f}s ({fixed_time/total_time*100:.1f}%)[/green]")
        console.log(f"[green]Finetune phase: {finetune_time:.1f}s ({finetune_time/total_time*100:.1f}%)[/green]")
        
        sys.exit(0)
    else:
        # Normal training mode
        console.log(f"[cyan]Normal training mode: {args.total_timesteps:,} timesteps on {args.town}[/cyan]")
        console.log(f"[cyan]Using vehicle: {args.vehicle}[/cyan]")
        env = DummyVecEnv([make_env(visualize=args.visualize, finetune_mode=args.finetune_mode, town=args.town, vehicle=args.vehicle) for _ in range(1)])  # type: ignore



    # Đảm bảo tất cả model chạy trên GPU
    if not torch.cuda.is_available():
        raise RuntimeError("GPU is required but not available!")
        
    policy_kwargs = dict(
        features_extractor_class=VAEStateExtractor,
        features_extractor_kwargs=dict(features_dim=512),
        net_arch=dict(pi=[512, 512], qf=[512, 512]),
        normalize_images=False  # Tắt VecTransposeImage vì chúng ta dùng VAE
    )



    # Thay thế checkpoint_callback bằng OverwriteCheckpointCallback
    # checkpoint_callback = OverwriteCheckpointCallback(save_path='./checkpoints/sac_carla_latest.zip', save_freq=5000)



    class LossLoggingCallback(BaseCallback):

        def __init__(self, log_interval: int = 1000, verbose: int = 1):

            super(LossLoggingCallback, self).__init__(verbose)

            self.log_interval = log_interval



        def _on_step(self) -> bool:

            if self.n_calls % self.log_interval == 0:

                self.logger.record("custom/progress", self.n_calls)

                if self.verbose > 0:

                    print(f"Step: {self.n_calls}")

            return True



    class StuckDetectionCallback(BaseCallback):     
        def __init__(self, verbose: int = 1):
            super(StuckDetectionCallback, self).__init__(verbose)
            self.last_episode_count = 0
            self.stuck_steps = 0
            self.max_stuck_steps = 15000  # Nếu 5000 steps không có episode mới thì stuck

        def _on_step(self) -> bool: 
            # Kiểm tra episode count từ environment
            if hasattr(self.training_env, 'envs') and len(self.training_env.envs) > 0:
                env = self.training_env.envs[0]
                if hasattr(env, 'episode_count'):
                    current_episode = env.episode_count
                    if current_episode > self.last_episode_count:
                        # Có episode mới, reset stuck counter
                        self.stuck_steps = 0
                        self.last_episode_count = current_episode
                        if self.verbose > 0:
                            console.log(f"[green]Episode {current_episode} completed at step {self.n_calls}[/green]")
                    else:
                        # Không có episode mới, tăng stuck counter
                        self.stuck_steps += 1
                        if self.stuck_steps % 1000 == 0:
                            console.log(f"[yellow]Warning: No new episode for {self.stuck_steps} steps[/yellow]")
                        
                        # Nếu stuck quá lâu, thử reset environment
                        if self.stuck_steps >= self.max_stuck_steps:
                            console.log(f"[red]Training stuck for {self.stuck_steps} steps! Attempting recovery...[/red]")
                            try:
                                # Reset environment
                                obs = self.training_env.reset()
                                console.log(f"[green]Environment reset successful[/green]")
                                self.stuck_steps = 0
                            except Exception as e:
                                console.log(f"[red]Failed to reset environment: {e}[/red]")
                                # Có thể cần restart training
                                return False  # Stop training
            return True

    class RenderCallback(BaseCallback):
        """Callback để render environment trong training"""
        def __init__(self, render_freq=1, verbose=0):
            super(RenderCallback, self).__init__(verbose)
            self.render_freq = render_freq
            
        def _on_step(self) -> bool:
            if self.n_calls % self.render_freq == 0:
                try:
                    # Gọi render cho environment
                    if hasattr(self.training_env, 'envs'):
                        self.training_env.envs[0].render()  # type: ignore
                except Exception as e:
                    # Ignore render errors để không làm crash training
                    pass
            return True

    class LearningRateSchedulerCallback(BaseCallback):
        """Callback để giảm learning rate theo thời gian và freeze khi agent học tốt"""
        def __init__(self, initial_lr=5e-5, decay_factor=0.95, decay_steps=50000, verbose=1):
            super(LearningRateSchedulerCallback, self).__init__(verbose)
            self.initial_lr = initial_lr
            self.decay_factor = decay_factor
            self.decay_steps = decay_steps
            self.last_decay_step = 0
            self.consecutive_good_episodes = 0
            self.last_episode_count = 0
            self.freeze_threshold = 5  # Freeze sau 5 episode tốt liên tiếp
            
        def _on_step(self) -> bool:
            # Kiểm tra episode progress
            if hasattr(self.training_env, 'envs') and len(self.training_env.envs) > 0:
                env = self.training_env.envs[0]
                if hasattr(env, 'episode_count') and hasattr(env, 'current_waypoint_index') and hasattr(env, 'waypoints'):
                    current_episode = env.episode_count
                    if current_episode > self.last_episode_count:
                        # Episode mới kết thúc
                        progress = env.current_waypoint_index / len(env.waypoints)
                        if progress > 0.5:  # Episode tốt (>50% progress)
                            self.consecutive_good_episodes += 1
                            if self.verbose > 0:
                                console.log(f"[green]Good episode {current_episode}: {progress:.1%} progress. Consecutive good: {self.consecutive_good_episodes}[/green]")
                        else:
                            self.consecutive_good_episodes = 0
                            if self.verbose > 0:
                                console.log(f"[yellow]Poor episode {current_episode}: {progress:.1%} progress. Reset consecutive count.[/yellow]")
                        
                        self.last_episode_count = current_episode
                        
                        # Freeze learning nếu có nhiều episode tốt liên tiếp
                        if self.consecutive_good_episodes >= self.freeze_threshold:
                            if self.model.learning_rate > 1e-6:  # Chỉ freeze nếu learning rate chưa quá thấp
                                self.model.learning_rate = 1e-6  # Set learning rate rất thấp
                                if self.verbose > 0:
                                    console.log(f"[bold green]FREEZING LEARNING: {self.consecutive_good_episodes} consecutive good episodes. LR set to 1e-6[/bold green]")
            
            # Giảm learning rate mỗi decay_steps (chỉ khi chưa freeze)
            if self.n_calls - self.last_decay_step >= self.decay_steps and self.model.learning_rate > 1e-6:
                current_lr = self.model.learning_rate
                new_lr = current_lr * self.decay_factor
                self.model.learning_rate = new_lr
                self.last_decay_step = self.n_calls
                
                if self.verbose > 0:
                    console.log(f"[cyan]Learning rate decayed: {current_lr:.2e} -> {new_lr:.2e} at step {self.n_calls}[/cyan]")
            return True

    class EpisodeEndCallback(BaseCallback):
        def __init__(self, verbose=0):
            super(EpisodeEndCallback, self).__init__(verbose)
            self.episode_count = 0
            self.last_log_step = 0

        def _on_step(self) -> bool:
            # Chỉ log mỗi 1000 steps để tránh spam
            if self.n_calls - self.last_log_step >= 1000:
                self.last_log_step = self.n_calls
                try:
                    if self.locals.get('dones', [False])[0]:
                        self.episode_count += 1
                        # Chỉ log số episode, không log chi tiết
                        if self.episode_count % 10 == 0:  # Log mỗi 10 episodes
                            console.log(f"[cyan]Completed {self.episode_count} episodes[/cyan]")
                except Exception as e:
                    pass  # Ignore callback errors
            return True


    loss_logging_callback = LossLoggingCallback(log_interval=1000, verbose=1)
    stuck_detection_callback = StuckDetectionCallback(verbose=1)
    episode_end_callback = EpisodeEndCallback(verbose=1)
    entropy_logging_callback = EntropyLoggingCallback(log_interval=1000, verbose=1)
    
    # Thêm checkpoint callback
    checkpoint_callback = OverwriteCheckpointCallback(save_path='./checkpoints/sac_carla_latest.zip', save_freq=5000, verbose=0)
    
    # THÊM: Best progress callback
    best_progress_callback = BestProgressCheckpointCallback(save_dir='./checkpoints/', min_improvement=0.01, verbose=1)
    
    # THÊM: Completion checkpoint callback
    completion_checkpoint_callback = CompletionCheckpointCallback(save_dir='./checkpoints/', verbose=1)
    
    # Setup callbacks list
    callbacks = [
        checkpoint_callback,
        best_progress_callback,  # THÊM: Save theo best progress
        loss_logging_callback,
        stuck_detection_callback,
        episode_end_callback,
        entropy_logging_callback
    ]

    if args.resume is not None and os.path.exists(args.resume):
        console.log(f"[yellow]Resuming training from checkpoint: {args.resume}[/yellow]")

        # Load the model
        model = CustomSAC.load(
            args.resume, 
            env=env,
            device="cuda",
            total_timesteps_for_entropy=args.total_timesteps,
        )

        # Nếu resume từ 'sac_carla_latest.zip', chỉ load đúng buffer 'sac_carla_latest_replay_buffer.pkl'
        checkpoint_dir = os.path.dirname(args.resume)
        checkpoint_name = os.path.basename(args.resume)
        if checkpoint_name == 'sac_carla_latest.zip':
            replay_buffer_path = os.path.join(checkpoint_dir, 'sac_carla_latest_replay_buffer.pkl')
            buffer_info = 'Latest (strict)'
        else:
            # Giữ logic cũ cho các checkpoint khác
            def find_matching_replay_buffer(checkpoint_path):
                checkpoint_dir = os.path.dirname(checkpoint_path)
                checkpoint_name = os.path.basename(checkpoint_path).replace('.zip', '')
                if '_steps' in checkpoint_name:
                    parts = checkpoint_name.split('_')
                    if len(parts) >= 3 and parts[-1] == 'steps':
                        steps_number = parts[-2]
                        expected_buffer_name = f"sac_carla_replay_buffer_{steps_number}_steps.pkl"
                        expected_path = os.path.join(checkpoint_dir, expected_buffer_name)
                        if os.path.exists(expected_path):
                            return expected_path, f"Exact match: {expected_buffer_name}"
                buffer_files = [file for file in os.listdir(checkpoint_dir) if file.endswith('_replay_buffer.pkl') and 'sac_carla' in file]
                if buffer_files:
                    buffer_files.sort(key=lambda x: os.path.getctime(os.path.join(checkpoint_dir, x)), reverse=True)
                    latest_buffer = os.path.join(checkpoint_dir, buffer_files[0])
                    return latest_buffer, f"Latest available: {buffer_files[0]}"
                return None, "No replay buffer found"
            replay_buffer_path, buffer_info = find_matching_replay_buffer(args.resume)
        console.log(f"[cyan]Replay buffer search: {buffer_info}[/cyan]")
        if replay_buffer_path and os.path.exists(replay_buffer_path):
            console.log(f"[green]Replay buffer file found: {os.path.basename(replay_buffer_path)}[/green]")
            if hasattr(model, 'load_replay_buffer'):
                try:
                    model.load_replay_buffer(replay_buffer_path)
                    console.log(f"[green]Replay buffer loaded successfully![/green]")
                except Exception as e:
                    console.log(f"[red]Failed to load replay buffer: {e}[/red]")
            else:
                console.log(f"[red]Model does not have load_replay_buffer method[/red]")
        else:
            console.log(f"[yellow]No matching replay buffer found for checkpoint[/yellow]")
        
        # Đảm bảo tất cả model components đều trên GPU
        if hasattr(model, 'policy') and hasattr(model.policy, 'features_extractor') and model.policy.features_extractor is not None:
            model.policy.features_extractor = model.policy.features_extractor.cuda()
        if hasattr(model, 'policy') and hasattr(model.policy, 'actor') and model.policy.actor is not None:
            model.policy.actor = model.policy.actor.cuda()
        if hasattr(model, 'policy') and hasattr(model.policy, 'critic') and model.policy.critic is not None:
            model.policy.critic = model.policy.critic.cuda()
            if hasattr(model.policy.critic, 'qf0'):
                model.policy.critic.qf0 = model.policy.critic.qf0.cuda()
            if hasattr(model.policy.critic, 'qf1'):
                model.policy.critic.qf1 = model.policy.critic.qf1.cuda()
        if hasattr(model, 'policy') and hasattr(model.policy, 'critic_target') and model.policy.critic_target is not None:
            model.policy.critic_target = model.policy.critic_target.cuda()
            if hasattr(model.policy.critic_target, 'qf0'):
                model.policy.critic_target.qf0 = model.policy.critic_target.qf0.cuda()
            if hasattr(model.policy.critic_target, 'qf1'):
                model.policy.critic_target.qf1 = model.policy.critic_target.qf1.cuda()
        
        # Update the logger
        model.set_logger(new_logger)
        
        # Calculate the remaining timesteps
        remaining_timesteps = args.total_timesteps - model.num_timesteps
        
        # Log the current state
        with torch.no_grad():
            if hasattr(model, 'log_ent_coef') and model.log_ent_coef is not None:
                current_alpha = torch.exp(model.log_ent_coef).item()
            else:
                current_alpha = 1.0
        
        console.log(f"[bold green]=== CHECKPOINT LOADED SUCCESSFULLY ===[/bold green]")
        console.log(f"[cyan]Checkpoint file: {args.resume}[/cyan]")
        console.log(f"[cyan]Current entropy coefficient: {current_alpha:.4f}[/cyan]")
        console.log(f"[cyan]Current timesteps: {model.num_timesteps}[/cyan]")
        console.log(f"[cyan]Remaining timesteps: {remaining_timesteps}[/cyan]")

        # Setup callbacks cho resume training
        callbacks = [
            checkpoint_callback,
            best_progress_callback,  # THÊM: Save theo best progress
            loss_logging_callback,
            stuck_detection_callback,
            episode_end_callback,
            entropy_logging_callback
        ]
        
        # Tiếp tục training với remaining_timesteps
        if remaining_timesteps > 0:
            console.log(f"[bold cyan]=== RESUMING TRAINING WITH {remaining_timesteps} TIMESTEPS ===[/bold cyan]")
            try:
                # THÊM: CUDA error handling
                max_retries = 3
                for retry in range(max_retries):
                    try:
                        # Clear GPU memory trước mỗi lần retry
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                            console.log(f"[cyan]Retry {retry + 1}/{max_retries}: Cleared GPU memory[/cyan]")
                        
                        model.learn(
                            total_timesteps=remaining_timesteps,
                            callback=callbacks,
                            log_interval=10,
                            progress_bar=True,
                            reset_num_timesteps=False
                        )
                        console.log(f"[bold green]=== RESUME TRAINING COMPLETED SUCCESSFULLY ===[/bold green]")
                        break  # Thành công, thoát khỏi retry loop
                        
                    except RuntimeError as e:
                        if "CUDA" in str(e) or "cuda" in str(e).lower():
                            console.log(f"[red]CUDA error on retry {retry + 1}: {e}[/red]")
                            if retry < max_retries - 1:
                                console.log(f"[yellow]Attempting recovery...[/yellow]")
                                # Clear GPU memory và đợi một chút
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                                time.sleep(5)  # Đợi 5 giây
                                continue
                            else:
                                console.log(f"[red]All retries failed. CUDA error persists.[/red]")
                                raise e
                        else:
                            raise e
                            
            except Exception as e:
                console.log(f"[bold red]ERROR in resume training: {e}[/bold red]")
                import traceback
                console.log(f"[red]Resume training traceback: {traceback.format_exc()}[/red]")
                raise e
        else:
            console.log(f"[yellow]No remaining timesteps to train (remaining_timesteps={remaining_timesteps})[/yellow]")
        
        # Kiểm tra model components
        if hasattr(model, 'policy') and hasattr(model.policy, 'features_extractor'):
            console.log(f"[green]Features extractor: {type(model.policy.features_extractor).__name__}[/green]")
        if hasattr(model, 'policy') and hasattr(model.policy, 'actor'):
            console.log(f"[green]Actor: {type(model.policy.actor).__name__}[/green]")
        if hasattr(model, 'policy') and hasattr(model.policy, 'critic'):
            console.log(f"[green]Critic: {type(model.policy.critic).__name__}[/green]")
    else:
        console.log("[cyan]Creating a new model.[/cyan]")
        
        # THÊM DEBUG VAE
        try:
            from auto_encoder.encoder import VariationalEncoder
            console.log(f"[cyan]Testing VAE encoder...[/cyan]")
            
            # Test VAE creation
            test_vae = VariationalEncoder(95)
            console.log(f"[green]VAE created successfully[/green]")
            
            # Test VAE loading
            vae_path = args.vae_path
            if os.path.exists(vae_path):
                test_vae.load()
                console.log(f"[green]VAE loaded from {vae_path}[/green]")
            else:
                console.log(f"[yellow]VAE file not found at {vae_path}, using random weights[/yellow]")
            
            # Luôn sử dụng GPU cho VAE
            if not torch.cuda.is_available():
                raise RuntimeError("GPU is required but not available!")
                
            test_vae = test_vae.cuda()
            test_vae = test_vae.half()  # Sử dụng FP16
            console.log(f"[green]VAE moved to GPU with FP16[/green]")
            
            # Test VAE forward pass
            test_vae.eval()
            for param in test_vae.parameters():
                param.requires_grad = False
                
            test_image = torch.randn(1, 3, 80, 160, device="cuda", dtype=torch.float16)  # Đưa input lên GPU với FP16
            with torch.no_grad():
                test_output = test_vae(test_image)
            console.log(f"[green]VAE test successful: input {test_image.shape} -> output {test_output.shape}[/green]")
            
        except Exception as e:
            console.log(f"[red]VAE test failed: {e}[/red]")
            import traceback
            console.log(f"[red]VAE traceback: {traceback.format_exc()}[/red]")
        
        # Đảm bảo tất cả model chạy trên GPU
        if not torch.cuda.is_available():
            raise RuntimeError("GPU is required but not available!")
            
        model = CustomSAC(
            "MultiInputPolicy",
            env,
            verbose=1,
            tensorboard_log="./sac_tensorboard/",
            device="cuda",
            learning_rate=learning_rate,
            buffer_size=10000,  # Tăng buffer size để ổn định hơn
            learning_starts=100,  # Tăng learning starts
            batch_size=batch_size,
            tau=tau,
            policy_kwargs=policy_kwargs,
            train_freq=(1, "step"),  # Train mỗi step
            gradient_steps=1,  # 1 gradient step per update
            ent_coef="auto",  # Tự động điều chỉnh entropy
            target_entropy="auto"  # Tự động điều chỉnh target entropy
        )
        
        # Đảm bảo tất cả model components đều trên GPU
        if hasattr(model, 'policy') and hasattr(model.policy, 'features_extractor') and model.policy.features_extractor is not None:
            model.policy.features_extractor = model.policy.features_extractor.cuda()
        if hasattr(model, 'policy') and hasattr(model.policy, 'actor') and model.policy.actor is not None:
            model.policy.actor = model.policy.actor.cuda()
        if hasattr(model, 'policy') and hasattr(model.policy, 'critic') and model.policy.critic is not None:
            model.policy.critic = model.policy.critic.cuda()
            if hasattr(model.policy.critic, 'qf0'):
                model.policy.critic.qf0 = model.policy.critic.qf0.cuda()
            if hasattr(model.policy.critic, 'qf1'):
                model.policy.critic.qf1 = model.policy.critic.qf1.cuda()
        if hasattr(model, 'policy') and hasattr(model.policy, 'critic_target') and model.policy.critic_target is not None:
            model.policy.critic_target = model.policy.critic_target.cuda()
            if hasattr(model.policy.critic_target, 'qf0'):
                model.policy.critic_target.qf0 = model.policy.critic_target.qf0.cuda()
            if hasattr(model.policy.critic_target, 'qf1'):
                model.policy.critic_target.qf1 = model.policy.critic_target.qf1.cuda()



        console.log("[bold green]Starting training...")
        
        # Setup callbacks
        callbacks = [
            checkpoint_callback,
            best_progress_callback,  # THÊM: Save theo best progress
            completion_checkpoint_callback,  # THÊM: Save khi hoàn thành route
            loss_logging_callback,
            stuck_detection_callback,
            episode_end_callback,
            entropy_logging_callback,
            LearningRateSchedulerCallback(initial_lr=learning_rate, decay_factor=0.95, decay_steps=50000, verbose=1)  # THÊM: Learning rate scheduling
        ]

    # THÊM TRY-CATCH VÀ DEBUG CHI TIẾT
    try:
        console.log(f"[cyan]Training for {args.total_timesteps} timesteps...[/cyan]")
        console.log(f"[cyan]Model device: {model.device}[/cyan]")
        console.log(f"[cyan]Environment observation space: {env.observation_space}[/cyan]")
        console.log(f"[cyan]Model policy: {model.policy}[/cyan]")
        console.log(f"[cyan]Setup {len(callbacks)} callbacks:[/cyan]")
        for i, callback in enumerate(callbacks):
            console.log(f"[cyan]  {i+1}. {type(callback).__name__}[/cyan]")
        
        # Test single step trước khi train
        console.log(f"[cyan]Testing single step...[/cyan]")
        try:
            obs = env.reset()
            # SỬA: VecEnv trả về tuple, cần lấy phần tử đầu tiên
            if isinstance(obs, tuple):
                obs = obs[0]
            console.log(f"[cyan]Reset successful, obs keys: {obs.keys() if isinstance(obs, dict) else 'not dict'}[/cyan]")
            
            action, _states = model.predict(obs, deterministic=True)
            console.log(f"[cyan]Predict successful, action shape: {action.shape}[/cyan]")
            
            obs, reward, done, info = env.step(action)
            # SỬA: VecEnv trả về tuple, cần lấy phần tử đầu tiên
            if isinstance(obs, tuple):
                obs = obs[0]
            if isinstance(reward, (list, tuple)):
                reward = reward[0]
            if isinstance(done, (list, tuple)):
                done = done[0]
            console.log(f"[green]Test observation shape: {obs['latent'].shape}, {obs['state'].shape}[/green]")
            console.log(f"[green]Test action shape: {action.shape}[/green]")
            console.log(f"[green]Test step successful: reward={reward}, done={done}[/green]")
            console.log(f"[green]All tests passed, starting training...[/green]")
        except Exception as e:
            console.log(f"[red]Test step failed: {e}[/red]")
            import traceback
            console.log(f"[red]Test traceback: {traceback.format_exc()}[/red]")
            raise e
        
        # THÊM DEBUG: Kiểm tra model state
        console.log(f"[cyan]Model learning rate: {model.learning_rate}[/cyan]")
        console.log(f"[cyan]Model buffer size: {model.buffer_size}[/cyan]")
        console.log(f"[cyan]Model batch size: {model.batch_size}[/cyan]")
        
        # Bắt đầu training với try-catch
        console.log(f"[bold cyan]=== STARTING MODEL.LEARN() ===[/bold cyan]")
        console.log(f"[cyan]About to call model.learn() with {args.total_timesteps} timesteps[/cyan]")
        try:
            # THÊM: CUDA error handling cho new training
            max_retries = 3
            for retry in range(max_retries):
                try:
                    # Clear GPU memory trước mỗi lần retry
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        console.log(f"[cyan]Retry {retry + 1}/{max_retries}: Cleared GPU memory[/cyan]")
                    
                    # Thêm debug trước khi gọi learn
                    console.log(f"[cyan]Model state before learn:[/cyan]")
                    console.log(f"[cyan]  - num_timesteps: {model.num_timesteps}[/cyan]")
                    console.log(f"[cyan]  - learning_starts: {model.learning_starts}[/cyan]")
                    console.log(f"[cyan]  - buffer_size: {model.buffer_size}[/cyan]")
                    
                    console.log(f"[cyan]Calling model.learn() now...[/cyan]")
                    try:
                        # Thêm debug trước khi gọi learn
                        console.log(f"[cyan]Environment state before learn:[/cyan]")
                        console.log(f"[cyan]  - env.num_envs: {env.num_envs}[/cyan]")
                        console.log(f"[cyan]  - env.observation_space: {env.observation_space}[/cyan]")
                        console.log(f"[cyan]  - env.action_space: {env.action_space}[/cyan]")
                        
                        # Test một step nữa để đảm bảo environment hoạt động
                        console.log(f"[cyan]Testing environment one more time...[/cyan]")
                        try:
                            console.log(f"[cyan]Calling env.reset()...[/cyan]")
                            test_obs = env.reset()
                            console.log(f"[cyan]env.reset() completed[/cyan]")
                            
                            console.log(f"[cyan]Calling env.step()...[/cyan]")
                            test_action = np.array([[0.0, 0.5, 0.0]])  # Throttle only
                            test_obs, test_reward, test_done, test_info = env.step(test_action)
                            console.log(f"[cyan]env.step() completed[/cyan]")
                            
                            console.log(f"[cyan]Test step successful: reward={test_reward}, done={test_done}[/cyan]")
                        except Exception as e:
                            console.log(f"[red]Test environment failed: {e}[/red]")
                            import traceback
                            console.log(f"[red]Test environment traceback: {traceback.format_exc()}[/red]")
                            raise e
                        
                        model.learn(
                            total_timesteps=args.total_timesteps, 
                            callback=callbacks,
                            log_interval=10,  # Tăng lên 10 để giảm overhead
                            progress_bar=True,  # Hiển thị progress bar
                            reset_num_timesteps=False
                        )
                        console.log(f"[bold green]=== TRAINING COMPLETED SUCCESSFULLY ===[/bold green]")
                        break  # Thành công, thoát khỏi retry loop
                        
                    except RuntimeError as e:
                        if "CUDA" in str(e) or "cuda" in str(e).lower():
                            console.log(f"[red]CUDA error on retry {retry + 1}: {e}[/red]")
                            if retry < max_retries - 1:
                                console.log(f"[yellow]Attempting recovery...[/yellow]")
                                # Clear GPU memory và đợi một chút
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                                time.sleep(5)  # Đợi 5 giây
                                continue
                            else:
                                console.log(f"[red]All retries failed. CUDA error persists.[/red]")
                                raise e
                        else:
                            raise e
                            
                except Exception as e:
                    console.log(f"[bold red]ERROR in model.learn() call: {e}[/bold red]")
                    import traceback
                    console.log(f"[red]Learn traceback: {traceback.format_exc()}[/red]")
                    raise e
        except Exception as e:
            console.log(f"[bold red]ERROR in model.learn(): {e}[/bold red]")
            import traceback
            console.log(f"[red]Full traceback: {traceback.format_exc()}[/red]")
            raise e
        
    except Exception as e:
        console.log(f"[bold red]ERROR during training: {e}[/bold red]")
        console.log(f"[red]Error type: {type(e).__name__}[/red]")
        import traceback
        console.log(f"[red]Traceback: {traceback.format_exc()}[/red]")
        raise e
        
        # Thêm debug thêm
        console.log(f"[red]Model state:[/red]")
        console.log(f"[red]  - num_timesteps: {getattr(model, 'num_timesteps', 'N/A')}[/red]")
        console.log(f"[red]  - learning_starts: {getattr(model, 'learning_starts', 'N/A')}[/red]")
        console.log(f"[red]  - buffer_size: {getattr(model, 'buffer_size', 'N/A')}[/red]")
        
        raise e



    # After model creation, update the environment with the model reference
    # Option 1: Add type ignore
    env.envs[0].model = model  # type: ignore

    # Option 2: Use setattr
    # setattr(env.envs[0], 'model', model)

    # Save replay buffer cùng model
    model_path = "sac_carla_model_enhanced"
    model.save(model_path)
    if hasattr(model, 'save_replay_buffer'):
        replay_buffer_path = model_path + "_replay_buffer.pkl"
        model.save_replay_buffer(replay_buffer_path)
        console.log(f"[green]Replay buffer saved to {replay_buffer_path}[/green]")
    console.log(f"[bold green]Model saved to {model_path}[/bold green]")