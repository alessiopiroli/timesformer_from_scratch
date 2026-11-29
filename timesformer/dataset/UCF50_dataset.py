import json

from torch.utils.data import Dataset
from torchcodec.decoders import VideoDecoder
from torchvision.transforms import v2


class UCF50Dataset(Dataset):
    def __init__(self, cfg, split="train"):
        self.cfg = cfg
        self.split = split
        self.n_frames = self.cfg.DATA.n_frames
        self.img_size = self.cfg.DATA.img_size

        if split not in ["train", "val"]:
            raise ValueError(f"Split {split} is not correct")

        if split == "train":
            with open("timesformer/dataset/ucf50_train_split.json", "r") as f:
                self.path_dict = json.load(f)
        else:
            with open("timesformer/dataset/ucf50_val_split.json", "r") as f:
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
        n_video_frames = len(decoder)
        assert n_video_frames >= self.n_frames
        video_idxs = list(range(0, n_video_frames, n_video_frames // self.n_frames))
        video_idxs = video_idxs[: self.n_frames]
        frames = decoder.get_frames_at(indices=video_idxs).data / 255.0
        frames = self.train_transform(frames) if self.split == "train" else self.val_transform(frames)
        class_idx = CLASS_TO_IDX[class_name]

        return frames, class_idx


CLASS_TO_IDX = {
    "BaseballPitch": 0,
    "Basketball": 1,
    "BenchPress": 2,
    "Biking": 3,
    "Billiards": 4,
    "BreastStroke": 5,
    "CleanAndJerk": 6,
    "Diving": 7,
    "Drumming": 8,
    "Fencing": 9,
    "GolfSwing": 10,
    "HighJump": 11,
    "HorseRace": 12,
    "HorseRiding": 13,
    "HulaHoop": 14,
    "JavelinThrow": 15,
    "JugglingBalls": 16,
    "JumpRope": 17,
    "JumpingJack": 18,
    "Kayaking": 19,
    "Lunges": 20,
    "MilitaryParade": 21,
    "Mixing": 22,
    "Nunchucks": 23,
    "PizzaTossing": 24,
    "PlayingGuitar": 25,
    "PlayingPiano": 26,
    "PlayingTabla": 27,
    "PlayingViolin": 28,
    "PoleVault": 29,
    "PommelHorse": 30,
    "PullUps": 31,
    "Punch": 32,
    "PushUps": 33,
    "RockClimbingIndoor": 34,
    "RopeClimbing": 35,
    "Rowing": 36,
    "SalsaSpin": 37,
    "SkateBoarding": 38,
    "Skiing": 39,
    "Skijet": 40,
    "SoccerJuggling": 41,
    "Swing": 42,
    "TaiChi": 43,
    "TennisSwing": 44,
    "ThrowDiscus": 45,
    "TrampolineJumping": 46,
    "VolleyballSpiking": 47,
    "WalkingWithDog": 48,
    "YoYo": 49,
}

IDX_TO_CLASS = {
    0: "BaseballPitch",
    1: "Basketball",
    2: "BenchPress",
    3: "Biking",
    4: "Billiards",
    5: "BreastStroke",
    6: "CleanAndJerk",
    7: "Diving",
    8: "Drumming",
    9: "Fencing",
    10: "GolfSwing",
    11: "HighJump",
    12: "HorseRace",
    13: "HorseRiding",
    14: "HulaHoop",
    15: "JavelinThrow",
    16: "JugglingBalls",
    17: "JumpRope",
    18: "JumpingJack",
    19: "Kayaking",
    20: "Lunges",
    21: "MilitaryParade",
    22: "Mixing",
    23: "Nunchucks",
    24: "PizzaTossing",
    25: "PlayingGuitar",
    26: "PlayingPiano",
    27: "PlayingTabla",
    28: "PlayingViolin",
    29: "PoleVault",
    30: "PommelHorse",
    31: "PullUps",
    32: "Punch",
    33: "PushUps",
    34: "RockClimbingIndoor",
    35: "RopeClimbing",
    36: "Rowing",
    37: "SalsaSpin",
    38: "SkateBoarding",
    39: "Skiing",
    40: "Skijet",
    41: "SoccerJuggling",
    42: "Swing",
    43: "TaiChi",
    44: "TennisSwing",
    45: "ThrowDiscus",
    46: "TrampolineJumping",
    47: "VolleyballSpiking",
    48: "WalkingWithDog",
    49: "YoYo",
}
