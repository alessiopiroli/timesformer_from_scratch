import os

import torch
from tqdm import tqdm

from timesformer.dataset.UCF11_dataset import IDX_TO_CLASS, UCF11Dataset
from timesformer.model.timesformer_model import TimeSformer
from timesformer.utils.misc import get_device, save_prediction_video, setup_logging


class Visualizer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.state_dict_path = self.cfg.LOGGING.trained_model
        self.logger, self.writer, self.experiment_dir = setup_logging(self.cfg)
        self.build_model()
        self.build_dataset()

    def build_model(self):
        self.device = get_device(self.logger)
        self.model = TimeSformer(self.cfg).to(self.device)
        state_dict = torch.load(self.state_dict_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def build_dataset(self):
        if self.cfg.DATA.dataset == "UCF11_updated_mpg":
            self.val_dataset = UCF11Dataset(self.cfg, split="val")
        else:
            raise ValueError(f"Could not recognize split dataset {self.cfg.DATA.dataset}")

    @torch.no_grad()
    def visualize(self):
        for idx in tqdm(range(len(self.val_dataset)), desc="Visualizing"):
            video, label = self.val_dataset[idx]
            video = video.to(self.device).unsqueeze(0)
            prediction = torch.argmax(self.model(video), dim=-1).item()

            video_path = self.val_dataset.paths_classes[idx][0]
            video_name = os.path.splitext(os.path.basename(video_path))[0]
            save_path = os.path.join(self.experiment_dir, f"{video_name}.mp4")

            save_prediction_video(video_path, IDX_TO_CLASS[prediction], prediction == label, save_path)
