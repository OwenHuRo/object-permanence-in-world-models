# Original experiment source

The two model packages and their analysis scripts retain the directory layout of the formal runs. The lightweight [Table 4 rebuild](../build_tables.py) uses the published scores directly. Full training additionally needs the compact TCOW data, upstream code and pretrained weights.

## Environment and inputs for the original runs

Run project Python in WSL Conda `occluded_wm`. The recorded GPU runs used PyTorch 2.7.1+cu128 and torchvision 0.22.1. The DINO supervisor and its original acceptance check record and enforce the experiment's RTX 5070 Ti environment. The table and figure scripts also run on CPU.

| Model | Assets relative to this directory |
|---|---|
| V-JEPA 1 | `models/V-JEPA1/jepa/` (upstream revision `51c59d5`) and `models/V-JEPA1/vitl16.pth.tar` |
| DINO-Foresight | `models/DINO-Foresight/source/` (revision `3ccd0f7`), `dinov2/` (revision `7764ea0`), `dinof_lowres.ckpt`, `pca_1152.pth` and the runtime dependency `einops` 0.8.1. The DINO asset paths are relative to `models/DINO-Foresight/`. |

The loaders verify source revisions and pretrained asset hashes. The compact scene archives live in `~/datasets/tcow/kubric_random/vjepa_permanence_compact/{train,val}/`. Each shard's preprocessing job also records which scenes lack a candidate. [V-JEPA loader](vjepa1_permanence/model.py) · [DINO loader](dino_foresight_permanence/model.py) · [Compact archive layout](outputs/vjepa1_permanence/analysis/kubric_archive.py)

## Run order

Run these commands from the team repository root. The manifest builder writes local paths into the working manifests so the training loader can open the compact scenes. It checks the ordered validation labels against the V-JEPA 2 reference at commit `7a7d7a3`.

```bash
conda activate occluded_wm
cd cross_model_generality/code
analysis=outputs/vjepa1_permanence/analysis
python "$analysis/reference_results.py" --team-repo ../..
python "$analysis/kubric_prepare.py" train_0000_0999
python "$analysis/kubric_prepare.py" train_3000_3599
python "$analysis/kubric_prepare.py" val_3600_3799
python "$analysis/kubric_manifest.py" training
python "$analysis/kubric_manifest.py" validation
python -m vjepa1_permanence.run_stage formal --microbatch 2
python -m dino_foresight_permanence.run --phase cache
python outputs/dino_foresight_permanence/analysis/audit_frame_labels.py
python -m dino_foresight_permanence.run
```

The DINO label audit independently reconstructs masks, visibility and validity for all five selected frames. The final DINO analysis reads the V-JEPA 1 formal labels and results for the matched-horizon comparison.

To redraw the figure from the two archived comparison CSVs, run the command below from this directory. The plot includes the team's V-JEPA 2 reference on the hidden-hit panel. The clean-loss panel covers V-JEPA 1 and DINO-Foresight, which share the continuously visible control clips.

```bash
python outputs/permanence_model_comparison/plot_results.py
```

The output is `outputs/permanence_model_comparison/permanence_results.png`. [Figure in the handoff](../figs/permanence_results.png)
