# Transcale

<p>
  <span>简体中文</span> | <a href="README.md">English</a>
</p>

> **Fidelity-First Transformer Image Super-Resolution & Optimization Pipeline**
> 
> 专注于超保真重建的二次元/写实图像超分与资产工程化管线。

---

## 🛠️ 核心工程亮点

*   **🛡️ 显存安全与物理分流机制 (Memory-Safe Chunking)**
    为彻底解决大尺寸图像超分时的 GPU 显存溢出（OOM）崩溃问题，`Transcale` 采用**“GPU 计算，CPU 组装”**的内存分流机制。脚本精准计算切片坐标，仅将 512px 级别的局部切片送入 GPU 计算，计算完后立刻将其释放并转移至物理内存（RAM）中的 CPU 画布进行组装，使普通消费级显卡亦能稳定输出 8K 乃至 16K 的超高清大图。
    
*   **🧩 渐变羽化缝隙融合算法 (Seam-Free Blending)**
    传统切片拼接极易在交界处留下明显的格线。`Transcale` 引入了重叠区域（Overlap）扫描与**归一化掩膜（`output_scan_mask`）平均融合算法**。在重叠的 64px 像素过渡带，通过数学均值羽化融合，完美抹平了注意力机制在边缘产生的畸变缝隙，保证图像色彩过渡纯净统一。
    
*   **🌈 广色域元数据物理克隆 (Wide-Gamut Metadata Preservation)**
    图像在进入 PyTorch 张量流时会丢失全部元信息。`Transcale` 拒绝粗暴地强制重写 sRGB，而是利用 `ExifTool` 物理级克隆原图的 **Display P3、AdobeRGB 等广色域 ICC 配置文件**与 EXIF 资产数据，保障在现代高素质屏幕上色彩 100% 完美复现。
    
*   **📐 超采样高保真重采样 (Fidelity-First Supersampling)**
    针对用户自定义的非 4 倍比例输出，采用“超采样”策略：先驱使 AI 以原生 4x 重建出信息密集的细节，再通过 CPU 在内存中执行高阶 **Lanczos 降采样（Anti-aliasing）**，极大地避免了图像由于过度锐化导致的“AI 塑料感”，保留了画师最本真的笔触肌理。
    
*   **🔄 优雅降级与软解耦设计 (Graceful Degradation)**
    系统依赖检测采用非阻塞式自适应架构。即使系统未安装外围优化工具（`oxipng` 或 `exiftool`），或用户主动追加 `--skip_post` 参数，主程序都将静默降级并自动绕过体积压缩与数据写入，确保核心的 AI 超分主流程在最小化服务器或容器中稳定运行。

---

## 🚀 快速启动

### 1. 克隆并安装环境
在您的 Linux（如 Arch Linux）或 macOS（Apple Silicon）终端下，执行一键式对齐脚本：
```bash
git clone https://github.com/Cornfy/transcale.git
cd transcale

# 物理对齐环境并拉取沙盒运行时依赖 (基于现代 uv 管理器)
chmod +x install.sh
./install.sh
```

### 2. 同步超分权重
从 Hugging Face 极速国内镜像源拉取您所需要的经典学术界/社区超分权重（如著名的 `AnimeSharp`、`Nomos8kDAT` 等）：
```bash
chmod +x download_models.sh
./download_models.sh
```

### 3. 一键超分运行
将需要放大的原始图像放入 `./Input` 目录，然后免激活直接运行：
```bash
# 获取帮助
uv run process.py --help

# 测试模式
uv run process.py --drun

# 快速开始（默认使用 Nomos8kDAT 算法，默认放大 4 倍）
uv run process.py

# 指定模型（如：动漫图推荐使用 AnimeSharp 算法）
uv run process.py --model 4x-AnimeSharp.pth

# 自定义参数（如指定模型，放大 2 倍输出，设置切块大小为 1024）
uv run process.py --model 4x-AnimeSharp.pth --scale 2.0 --tile 1024

# 纯净超分模式（跳过所有体积压缩、元数据克隆与物理归档后处理）
uv run process.py --skip_post
```

---

## 🧠 核心超分权重导览

运行 `uv run process.py -h` 可呼出精美的控制台导览面板。

| 权重文件 (Model) | 适用场景 / 风格 | 特点描述 |
| :--- | :--- | :--- |
| **`4x-AnimeSharp.pth`** | 赛璐璐动漫、高对比度线条画风 | 线条重构干净圆滑，有效平衡边缘锐化与色彩过渡，防止断层。 |
| **`4x_fatal_Anime.pth`** | 手绘风动漫、厚涂彩画、水彩插画 | 极力避免塑料抹平感，完美保留画笔笔触、杂质细节与原画肌理。 |
| **`4x-Swin2SR-Compressed.pth`** | 低清老旧图片、网图截图、表情包 | 基于 SwinV2 Transformer 专门针对 JPEG 压缩块和伪影进行强力清除。 |
| **`4x-Nomos8kDAT.pth`** | 真实照片、风景摄影、三次元人像 | 基于 8000 张真实照片训练，细节还原极度自然，无动漫模型的矢量感。 |

---

## ⚙️ 外部工具链 (可选安装)

为了获得完整的无损体积优化与色彩找回支持：
*   **Linux (Arch)**: `sudo pacman -S exiftool oxipng`
*   **macOS**: `brew install exiftool oxipng`

---

## ⚖️ 授权协议

本项目采用 [MIT License](LICENSE) 授权协议发布。
