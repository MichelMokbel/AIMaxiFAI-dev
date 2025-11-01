# AI Trainer Hardware Setup - Jetson Orin Nano Configuration

## Core Computing Platform
| Component | Model | Specifications | Price (USD) | Priority | Notes |
|-----------|-------|---------------|-------------|----------|-------|
| Main Computer | NVIDIA Jetson Orin Nano Developer Kit | 8GB RAM, 1024 CUDA cores, ARM Cortex-A78AE | $499 | Essential | Primary processing unit |
| Operating System | JetPack 5.x | NVIDIA's optimized Linux distribution | Free | Essential | Includes AI libraries |

## Camera Options (Choose One)
| Component | Model | Specifications | Price (USD) | Priority | Notes |
|-----------|-------|---------------|-------------|----------|-------|
| USB Camera (Recommended) | Logitech C920 | 1080p30, USB 3.0, good OpenCV support | $80 | Essential | Plug-and-play setup |
| USB Camera (Budget) | Logitech C270 | 720p30, USB 2.0 | $30 | Alternative | Lower quality but functional |
| USB Camera (Premium) | Logitech Brio | 4K30, USB 3.0, superior quality | $200 | Optional | Use at 1080p for performance |
| MIPI Camera (Budget) | IMX219 Camera Module | 8MP, direct Jetson connection | $25 | Alternative | Requires ribbon cable setup |
| MIPI Camera (Better) | IMX477 Camera Module | 12MP, direct Jetson connection | $80 | Alternative | Lower CPU overhead |

## Storage Solutions
| Component | Model | Specifications | Price (USD) | Priority | Notes |
|-----------|-------|---------------|-------------|----------|-------|
| Boot Storage | SanDisk Ultra microSD 128GB | Class 10, U3, A1 | $20 | Essential | Minimum for OS |
| Boot Storage (Recommended) | SanDisk Ultra microSD 256GB | Class 10, U3, A1 | $30 | Recommended | Better for development |
| External Storage | Samsung T7 USB SSD 500GB | USB 3.2, 1050 MB/s read | $60 | Recommended | For video processing |
| External Storage (Budget) | Generic USB 3.0 SSD 500GB | USB 3.0, ~400 MB/s read | $40 | Alternative | Slower but functional |

## Power and Cooling
| Component | Model | Specifications | Price (USD) | Priority | Notes |
|-----------|-------|---------------|-------------|----------|-------|
| Power Supply | Official Jetson Orin Nano PSU | 19V/4.74A (90W) | $40 | Essential | Guaranteed compatibility |
| Power Supply (Alt) | USB-C PD Charger 65W+ | USB-C PD 3.0 compatible | $25 | Alternative | Check compatibility first |
| Cooling Fan | Noctua NF-A4x10 5V | 40mm, 5V, quiet operation | $15 | Recommended | Better than stock fan |
| Heat Sink | Stock or Passive Heat Sink | Aluminum, thermal interface | $10 | Essential | Usually included |

## Audio Components
| Component | Model | Specifications | Price (USD) | Priority | Notes |
|-----------|-------|---------------|-------------|----------|-------|
| Speakers | Logitech Z120 | USB powered, compact | $15 | Recommended | For voice feedback |
| Headphones | Any 3.5mm headphones | Standard audio jack | $20 | Optional | Development/testing |
| USB Audio | External USB audio interface | Better audio quality | $30 | Optional | If audio quality issues |

## Accessories and Mounting
| Component | Model | Specifications | Price (USD) | Priority | Notes |
|-----------|-------|---------------|-------------|----------|-------|
| Case | Jetson Nano Acrylic Case | Ventilated design | $25 | Recommended | Protection + airflow |
| Camera Mount | Adjustable tripod/mount | Height adjustable, stable | $30 | Essential | For proper positioning |
| HDMI Cable | Standard HDMI cable | For development monitor | $10 | Development | Not needed for deployment |
| Ethernet Cable | Cat6 ethernet cable | Gigabit networking | $10 | Optional | WiFi is built-in |
| USB Hub | USB 3.0 hub (4-port) | Additional USB ports | $15 | Optional | If more ports needed |

## Development Setup (Optional)
| Component | Model | Specifications | Price (USD) | Priority | Notes |
|-----------|-------|---------------|-------------|----------|-------|
| Monitor | Any HDMI monitor | 1080p minimum | $150 | Development | For initial setup |
| Keyboard | USB keyboard | Standard layout | $20 | Development | For configuration |
| Mouse | USB mouse | Basic optical mouse | $10 | Development | For configuration |

## Total Cost Breakdown

### Minimal Setup (Essential Only)
- Jetson Orin Nano Kit: $499
- Logitech C920 Camera: $80
- 256GB microSD: $30
- Power Supply: $40
- Camera Mount: $30
- **Total: $679**

### Recommended Setup
- Jetson Orin Nano Kit: $499
- Logitech C920 Camera: $80
- 256GB microSD: $30
- Samsung T7 SSD 500GB: $60
- Power Supply: $40
- Noctua Fan: $15
- Ventilated Case: $25
- Logitech Z120 Speakers: $15
- Camera Mount: $30
- **Total: $794**

### Premium Setup
- Jetson Orin Nano Kit: $499
- Logitech Brio Camera: $200
- 256GB microSD: $30
- Samsung T7 SSD 500GB: $60
- Power Supply: $40
- Noctua Fan: $15
- Ventilated Case: $25
- USB Audio Interface: $30
- Professional Camera Mount: $50
- **Total: $949**

## Performance Expectations with This Setup

### Video Processing
- **Input Resolution**: 1080p
- **Processing Resolution**: 720p (upscaled to 1080p output)
- **Frame Rate**: 15-20 FPS
- **Latency**: 50-100ms for pose detection

### Model Performance
- **Pose Estimation**: YOLOv8n (nano version)
- **Segmentation**: Disabled to save resources
- **Velocity Calculations**: Simplified metrics only
- **Memory Usage**: ~4-6GB RAM

### Code Optimizations Required
1. Switch from YOLOv11s to YOLOv8n
2. Disable PersonSegmenter module
3. Reduce video resolution during processing
4. Simplify velocity calculations
5. Enable TensorRT optimization
