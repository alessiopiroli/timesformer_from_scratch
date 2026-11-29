# TimeSformer from scratch
<div style="display: flex; gap: 5px;">
<a href="https://arxiv.org/abs/2102.05095">
<img src="https://img.shields.io/badge/Arxiv-Paper-green" alt="Arxiv Paper" />
</a>
</div>

###
Implementing ["Is Space-Time Attention All You Need for Video Understanding?"](https://arxiv.org/abs/2102.05095) from scratch.

### Clone and install dependencies
``` 
git clone https://github.com/alessiopiroli/timesformer_from_scratch
pip install -r requirements.txt 
```

### Data preparation
```
python -m timesformer.dataset.make_splits <config_file_path> <split_ratio> --dataset <datasetname> --seed <seed>
```

### Train
``` 
python train.py timesformer/config/timesformer_config.yaml
```

### Visualize
```
python visualize.py timesformer/config/timesformer_config.yaml
```

### Qualitative results
> Qualitative video classification results on the UCF11 validation set.

<p align="center">
  <img src="artifacts/timesformer.webp" alt="TimeSformer predictions on the UCF11 validation set.">
</p>