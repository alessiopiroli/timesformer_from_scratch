import json

from torch.utils.data import Dataset
from torchcodec.decoders import VideoDecoder
from torchvision.transforms import v2


class UCF11Dataset(Dataset):
    def __init__(self, cfg, split="train"):
        self.cfg = cfg
        self.split = split
        self.n_frames = self.cfg.DATA.n_frames
        self.img_size = self.cfg.DATA.img_size

        if split not in ["train", "val"]:
            raise ValueError(f"Split {split} is not correct")

        if split == "train":
            with open("timesformer/dataset/ucf11_train_split.json", "r") as f:
                self.path_dict = json.load(f)
        else:
            with open("timesformer/dataset/ucf11_val_split.json", "r") as f:
                self.path_dict = json.load(f)

        self.paths_classes = []

        for path, cls in self.path_dict.items():
            item = []
            item.append(path)
            item.append(cls)
            self.paths_classes.append(item)

        self.train_transform = v2.Compose(
            [
                v2.Resize((self.img_size, self.img_size)),
                v2.RandomHorizontalFlip(p=0.3),
                v2.RandomRotation(15),
                v2.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.35),
                v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

        self.val_transform = v2.Compose(
            [
                v2.Resize((self.img_size, self.img_size)),
                v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return len(self.path_dict.keys())

    def __getitem__(self, idx):
        item = self.paths_classes[idx]
        path, class_name = item[0], item[1]
        decoder = VideoDecoder(path, seek_mode="exact")
        n_video_frames = len(decoder) - 12
        assert n_video_frames >= self.n_frames
        video_idxs = list(range(0, n_video_frames, n_video_frames // self.n_frames))
        video_idxs = video_idxs[: self.n_frames]
        frames = decoder.get_frames_at(indices=video_idxs).data / 255.0
        frames = self.train_transform(frames) if self.split == "train" else self.val_transform(frames)
        class_idx = CLASS_TO_IDX[class_name]

        return frames, class_idx


CLASS_TO_IDX = {
    "basketball": 0,
    "biking": 1,
    "diving": 2,
    "golf_swing": 3,
    "horse_riding": 4,
    "soccer_juggling": 5,
    "swing": 6,
    "tennis_swing": 7,
    "trampoline_jumping": 8,
    "volleyball_spiking": 9,
    "walking": 10,
}

IDX_TO_CLASS = {
    0: "basketball",
    1: "biking",
    2: "diving",
    3: "golf_swing",
    4: "horse_riding",
    5: "soccer_juggling",
    6: "swing",
    7: "tennis_swing",
    8: "trampoline_jumping",
    9: "volleyball_spiking",
    10: "walking",
}
