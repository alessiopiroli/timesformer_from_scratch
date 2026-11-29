import logging
import os
import time

import numpy as np
import torch
import yaml
from easydict import EasyDict as edict
from PIL import Image, ImageDraw, ImageFont
from torch.utils.tensorboard import SummaryWriter
from torchcodec.decoders import VideoDecoder
from torchcodec.encoders import VideoEncoder
from torchinfo import summary
from torchvision.transforms import v2


def load_config(config_path):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    return edict(config)


def setup_logging(config):
    base_dir = config.LOGGING.logging_dir
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    experiment_dir = os.path.join(base_dir, f"exp_{timestamp}")
    os.makedirs(experiment_dir, exist_ok=True)

    log_file = os.path.join(experiment_dir, "log.log")
    logger = logging.getLogger("logger")
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        fh = logging.FileHandler(log_file, mode="a")
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)

    tb_dir = os.path.join(experiment_dir, "tensorboard")
    os.makedirs(tb_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_dir)

    logger.info(f"Experiment logs saved to: {experiment_dir}")

    return logger, writer, experiment_dir


def get_device(logger):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    logger.info(f"Device: {device}")

    return device


def log_model(cfg, logger, model, device):
    B = cfg.TRAINER.batch_size
    F = cfg.DATA.n_frames
    img_size = cfg.DATA.img_size
    imgs = torch.rand(B, F, 3, img_size, img_size, device=device)

    model_summary = summary(model, input_data=[imgs], verbose=0)

    logger.info(f"Model summary:\n{model_summary}")


def log_epoch(logger, writer, epoch, n_epochs, train_loss, val_loss, accuracy, experiment_dir, model):
    logger.info(
        f"Epoch {epoch+1}/{n_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
        f"Val Acc: {accuracy * 100:.2f}%"
    )

    writer.add_scalars("loss", {"train": train_loss, "validation": val_loss}, epoch + 1)
    writer.add_scalar("validation/accuracy", accuracy * 100, epoch + 1)

    save_path = os.path.join(experiment_dir, f"model_epoch_{epoch+1}.pth")
    torch.save(model.state_dict(), save_path)


def save_prediction_video(video_path, class_name, is_correct, save_path, width=320, height=240, bar_height=40, fps=30):
    decoder = VideoDecoder(video_path, seek_mode="exact")
    frames = []

    for i in range(len(decoder)):
        try:
            frames.append(decoder[i])
        except RuntimeError:
            break

    frames = torch.stack(frames)
    frames = v2.functional.resize(frames, [height, width], antialias=True)

    color = (90, 200, 90) if is_correct else (220, 60, 60)
    bar = Image.new("RGB", (width, bar_height), (30, 30, 30))
    draw = ImageDraw.Draw(bar)
    font = ImageFont.load_default(size=24)
    draw.text((width // 2, bar_height // 2), class_name, fill=color, font=font, anchor="mm")
    bar = torch.from_numpy(np.array(bar)).permute(2, 0, 1)

    bar = bar.unsqueeze(0).expand(frames.shape[0], -1, -1, -1)
    frames = torch.cat([bar, frames], dim=2)

    encoder = VideoEncoder(frames, frame_rate=fps)
    encoder.to_file(save_path, codec="libx264", pixel_format="yuv420p", crf=18)
