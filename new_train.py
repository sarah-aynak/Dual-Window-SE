import torch
import traceback
from torch.utils.data import DataLoader
from data.dataset import EdinburghTrainDataset
from model.DNN import DNN
from config.option import parse
from model.loss import l_ri_mag, l_wav_mag

# --- CONFIG ---
opt_train = parse("config/train.yaml")
device = opt_train["device"]
BATCHES_TO_TEST = 8   # run only this many batches and stop (set to None to run all)
VERBOSE_HOOKS = True  # set False to reduce log noise

# --- instantiate models (as in your training) ---
DNN1 = DNN(iFM=1, oFM=1, T=1, F=129, type="DNN1", opt=opt_train).to(device)
DNN2 = DNN(iFM=1, oFM=1, T=1, F=129, type="DNN2", opt=opt_train).to(device)

# optionally load pretrained here if you want

# --- small dataset loader ---
dataset = EdinburghTrainDataset(
    noisy_speech_dir=opt_train["dataset"]["train"]["source"],
    clean_speech_dir=opt_train["dataset"]["train"]["target"]
)
dataloader = DataLoader(dataset, batch_size=opt_train["train"]["batch_size"], shuffle=False)

# --- helper: forward hooks to log outputs per-module ---
module_logs = []  # will hold tuples (module_name, idx, out_shape, dtype, is_complex, tensor_version)

def make_hook(name):
    def hook(module, inp, out):
        # out can be tensor or tuple/list
        outs = out if isinstance(out, (list, tuple)) else (out,)
        for i, t in enumerate(outs):
            try:
                shape = tuple(t.shape)
            except Exception:
                shape = str(type(t))
            # dtype detection & complex check
            try:
                is_complex = torch.is_complex(t)
            except Exception:
                is_complex = False
            # try to get ._version if present (helps detect in-place modifications)
            ver = getattr(t, "_version", None)
            module_logs.append((name, i, shape, str(t.dtype) if hasattr(t, "dtype") else None, is_complex, ver))
            if VERBOSE_HOOKS:
                print(f"[HOOK] {name} - out[{i}] shape={shape} dtype={getattr(t,'dtype',None)} complex={is_complex} _version={ver}")
    return hook

# register hooks on complexPyTorch conv/transposes and other submodules
hooks = []
for name, module in list(DNN1.named_modules()) + list(DNN2.named_modules()):
    # register a hook for every submodule for thoroughness (narrow down later as needed)
    # avoid very common harmless modules if you want less noise (BatchNorm, ModuleList, etc.)
    h = module.register_forward_hook(make_hook(name))
    hooks.append(h)

# --- enable anomaly detection globally ---
torch.autograd.set_detect_anomaly(True)

# --- diagnostic training loop: forward + backward, capture exceptions ---
batch_count = 0
try:
    for batch_idx, (x, y1, y2) in enumerate(dataloader):
        batch_count += 1
        x = x.to(device)
        y1 = y1.to(device)
        y2 = y2.to(device)

        print(f"\n=== Batch {batch_idx} — Starting ===")
        print("x shape:", x.shape, " dtype:", x.dtype, " is_complex:", torch.is_complex(x))
        print("y1 shape:", y1.shape, " dtype:", y1.dtype, " is_complex:", torch.is_complex(y1))
        print("y2 shape:", y2.shape, " dtype:", y2.dtype, " is_complex:", torch.is_complex(y2))

        # clear module logs for this batch
        module_logs.clear()

        # Forward
        y_pred1 = DNN1(x)
        print(f"Batch {batch_idx} — y_pred1 shape: {y_pred1.shape} dtype: {getattr(y_pred1,'dtype',None)} is_complex: {torch.is_complex(y_pred1)}")

        y_pred2 = DNN2(y_pred1)
        print(f"Batch {batch_idx} — y_pred2 shape: {y_pred2.shape} dtype: {getattr(y_pred2,'dtype',None)} is_complex: {torch.is_complex(y_pred2)}")

        # Compute losses (no reduction here so we can inspect shapes)
        l1_all = l_ri_mag(y_pred1, y1)   # returns per-sample vector as in your loss
        l2_all = l_wav_mag(y_pred2, y2)

        print(f"[DEBUG] l1_all shape: {tuple(l1_all.shape)}  l2_all shape: {tuple(l2_all.shape)}")
        l1 = l1_all.reshape(-1).mean()
        l2 = l2_all.reshape(-1).mean()
        print(f"Batch {batch_idx} — loss1: {l1.item():.6f}  loss2: {l2.item():.6f}")

        # Backward under anomaly context so PyTorch prints the failing op name if something goes wrong
        with torch.autograd.detect_anomaly():
            # Zero grads before backward (mirror real training order)
            for p in list(DNN1.parameters()) + list(DNN2.parameters()):
                if p.grad is not None:
                    p.grad.detach_()
                    p.grad.zero_()

            # Do the two-step backward (as in your training)
            l1.backward(retain_graph=True)
            print(f"Batch {batch_idx} — l1.backward() completed successfully")
            l2.backward()
            print(f"Batch {batch_idx} — l2.backward() completed successfully")

        # optionally step optimizers (skipped here - this is diagnostic only)
        print(f"=== Batch {batch_idx} — End (module logs saved: {len(module_logs)}) ===\n")

        # break when we've done a few batches to reproduce
        if BATCHES_TO_TEST is not None and batch_count >= BATCHES_TO_TEST:
            print(f"Reached {BATCHES_TO_TEST} batches — stopping diagnostic run.")
            break

except Exception as e:
    print("\n\n***** EXCEPTION RAISED DURING BACKWARD *****")
    traceback.print_exc()
    print("\nLast 50 module hook logs (most recent first):")
    for entry in module_logs[-50:][::-1]:
        # entry = (module_name, idx, shape, dtype, is_complex, ver)
        print(entry)
    # save a small torch.save for inspection if running on a remote job:
    try:
        torch.save({
            "exception": str(e),
            "module_logs": module_logs,
            "batch_idx": batch_idx,
            "sample_x_shape": tuple(x.shape) if 'x' in locals() else None,
        }, "debug_failure_dump.pt")
        print("Wrote debug_failure_dump.pt to the working directory.")
    except Exception as s:
        print("Failed to write debug_failure_dump.pt:", s)

finally:
    # remove hooks
    for h in hooks:
        h.remove()
    print("Diagnostic run finished.")
