# �� CARLA SAC Training with VAE

Pipeline training SAC (Soft Actor-Critic) agent để lái xe tự động trong môi trường mô phỏng CARLA, sử dụng VAE (Variational Autoencoder) để trích xuất đặc trưng từ ảnh camera.

## ✨ Tính năng chính

- **VAE Integration**: Sử dụng VAE pretrained để encode ảnh camera thành latent vector
- **GPU Acceleration**: Tất cả model chạy trên GPU với tối ưu hóa
- **AMP Training**: Automatic Mixed Precision để tăng tốc training
- **Curriculum Learning**: Tăng độ khó theo thời gian
- **Real-time Visualization**: Hiển thị màn hình lái xe khi training
- **Auto CARLA**: Tự động khởi động CARLA server
- **Comprehensive Logging**: TensorBoard logging chi tiết

## 🏗️ Cấu trúc dự án

```
Carla/
├── auto_encoder/          # VAE models và dataset
│   ├── encoder.py        # VAE encoder implementation
│   ├── train_vae.py      # VAE training script
│   ├── test_vae.py       # VAE testing script
│   ├── model/           # Pretrained VAE models
│   └── dataset/         # Training data cho VAE
├── env/                  # Environment và sensors
│   ├── sensors.py       # Camera, collision, lidar sensors
│   └── curriculum.py    # Curriculum learning wrapper
├── models/              # Feature extractors
│   └── features_extractor.py  # VAEStateExtractor
├── checkpoints/         # Model checkpoints
├── sac_tensorboard/     # Training logs
├── carla_env.py         # CARLA environment
├── train_sac_carla.py   # Main training script (60 FPS - đã tối ưu)
├── run_curriculum_training.py  # Curriculum learning script
├── requirements.txt     # Dependencies
└── README.md
```

## 🚀 Cài đặt

### 1. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

### 2. Cài đặt CARLA

Tải CARLA 0.10.0 từ [official website](https://carla.org/) và giải nén vào thư mục mong muốn.

### 3. Chuẩn bị VAE model

Đảm bảo VAE model đã được train và lưu tại:
```
auto_encoder/model/var_encoder_model.pth
```

## 🎯 Sử dụng

### Curriculum Learning Strategy

**Giai đoạn 1: Fixed Training**
- Spawn point cố định theo map config
- Route cố định với total_distance xác định
- Agent học kỹ năng lái xe cơ bản
- Training ổn định và nhanh

**Giai đoạn 2: Finetune Training**
- Random spawn points
- Random routes hoặc mixed logic
- Agent học generalization
- Tăng robustness

### Training cơ bản

```bash
# Training với FPS cao (60 FPS) - Khuyến nghị
python train_sac_carla.py --total_timesteps 150000

# Training với visualization
python train_sac_carla.py --total_timesteps 150000 --visualize

# Training với town cụ thể
python train_sac_carla.py --total_timesteps 150000 --town Town02

# Training ngắn để test
python train_sac_carla.py --total_timesteps 1000
```

### Curriculum Learning (Khuyến nghị)

```bash
# Curriculum learning: Fixed -> Finetune (Town02)
python train_sac_carla.py --curriculum --fixed_timesteps 50000 --finetune_timesteps 50000 --town Town02

# Curriculum learning với visualization (Town07)
python train_sac_carla.py --curriculum --fixed_timesteps 50000 --finetune_timesteps 50000 --town Town07 --visualize
```

### Finetune Mode

```bash
# Finetune với random spawn points (Town02)
python train_sac_carla.py --total_timesteps 50000 --finetune_mode --town Town02

# Finetune với learning rate thấp hơn (Town07)
python train_sac_carla.py --total_timesteps 50000 --finetune_mode --town Town07 --learning_rate 1e-4
```

### Resume training

```bash
# Resume từ checkpoint
python train_sac_carla.py --resume ./checkpoints/sac_carla_6000_steps.zip --total_timesteps 150000
```

### Hyperparameter optimization

```bash
# Chạy hyperparameter optimization trước khi training
python train_sac_carla.py --optimize --total_timesteps 150000
```

## ⚙️ Tùy chọn

### Training Options

- `--total_timesteps`: Số timesteps training (default: 150000)
- `--resume`: Đường dẫn đến checkpoint để resume
- `--optimize`: Chạy hyperparameter optimization
- `--visualize`: Bật visualization khi training
- `--use_amp`: Bật Automatic Mixed Precision (default: True)
- `--max_grad_norm`: Maximum gradient norm cho clipping (default: 1.0)

### CARLA Options

- `--carla_path`: Đường dẫn đến CarlaUnreal.exe
- `--carla_args`: Arguments bổ sung cho CARLA server

### VAE Options

- `--vae_path`: Đường dẫn đến VAE model (default: ./auto_encoder/model/var_encoder_model.pth)

## 📊 Monitoring

### TensorBoard

```bash
tensorboard --logdir ./sac_tensorboard/
```

### Logs

- Training logs: `./sac_tensorboard/`
- Model checkpoints: `./checkpoints/`
- Final model: `sac_carla_model_enhanced.zip`

## 🔧 Kiến trúc hệ thống

### Pipeline hoạt động

1. **Camera Image** → **VAE Encoder** (GPU + FP16) → **Latent Vector** (95-dim)
2. **Latent Vector + State** → **VAEStateExtractor** (GPU) → **Features**
3. **Features** → **SAC Actor/Critic** (GPU + AMP) → **Actions**

### Environment

- **Observation Space**: 
  - `latent`: Box(95,) - VAE latent vector
  - `state`: Box(5,) - [throttle, speed, normalized_velocity, distance_from_center, angle_to_waypoint]
- **Action Space**: Box(3,) - [steering, throttle, brake]

### Model Architecture

- **VAE**: VariationalEncoder với latent_dim=95
- **Feature Extractor**: VAEStateExtractor (MLP: 100→256→512)
- **SAC**: MultiInputPolicy với net_arch=[512, 512]

## 🚀 Performance

### Tối ưu hóa GPU

- **VAE**: Chạy trên GPU với FP16 để encode nhanh
- **RL Agent**: Chạy trên GPU với AMP để training hiệu quả
- **Memory Management**: Tự động clear GPU cache

### Tốc độ training

- **VAE Encoding**: ~15-20 FPS
- **Training Speed**: ~60 iterations/second
- **Environment FPS**: 60 FPS
- **GPU Memory**: ~2-4GB VRAM
- **Performance**: Đã tối ưu cho FPS cao

## 🔧 Troubleshooting

### Lỗi GPU

```bash
# Kiểm tra GPU
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

### Lỗi CARLA connection

```bash
# Khởi động CARLA thủ công
CarlaUnreal.exe -nosound -carla-server -carla-port=2000
```

### Lỗi VAE model

Đảm bảo VAE model tồn tại:
```bash
ls auto_encoder/model/var_encoder_model.pth
```

### Lỗi memory

Giảm batch size hoặc buffer size trong `train_sac_carla.py`:
```python
buffer_size=1000,  # Giảm từ 50000
batch_size=256,    # Giảm từ 512
```

## 📈 Tips & Tricks

1. **Curriculum Learning**: Environment tự động tăng độ khó
2. **Reward Shaping**: Đã được tối ưu cho lái xe an toàn
3. **Hyperparameters**: Có thể tune learning_rate, tau, ent_coef
4. **Visualization**: Bật `--visualize` để xem agent lái xe real-time

## 🤝 Contributing

1. Fork repository
2. Tạo feature branch
3. Commit changes
4. Push to branch
5. Tạo Pull Request

## 📄 License

MIT License

---

**Lưu ý**: Dự án này yêu cầu GPU với CUDA support để chạy hiệu quả. Training trên CPU có thể chậm hơn đáng kể. 