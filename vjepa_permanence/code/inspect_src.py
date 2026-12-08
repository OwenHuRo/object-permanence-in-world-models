import inspect, transformers.models.vjepa2.modeling_vjepa2 as M
for name in ["VJEPA2Model.forward", "VJEPA2Predictor.forward", "VJEPA2Encoder.forward", "apply_masks"]:
    obj = M
    for p in name.split("."): obj = getattr(obj, p)
    print("=" * 20, name); print(inspect.getsource(obj))
