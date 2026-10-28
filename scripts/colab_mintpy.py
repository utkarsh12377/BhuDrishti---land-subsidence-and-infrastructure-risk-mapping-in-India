# %% [markdown]
# # BhuDrishti: run the MintPy baseline on Google Colab or Kaggle
#
# Open this file in Colab (File > Upload notebook accepts .py with `# %%` cells via jupytext), or
# copy the cells. It expects the clipped HyP3 products and the config written by
# `bhudrishti prepare-mintpy` to be in your Google Drive under `BhuDrishti/`.
#
# Credentials: nothing here asks for a password. For ERA5 (`--tropo pyaps`) upload your own
# `.cdsapirc` file when prompted; it is written to the runtime's home folder only.

# %%
import os
import subprocess
import sys

IN_COLAB = "google.colab" in sys.modules
REGION, TRACK = "kapashera", "A027"

# %%
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mintpy", "pyaps3"], check=True)

# %%
if IN_COLAB:
    from google.colab import drive

    drive.mount("/content/drive")
    ROOT = "/content/drive/MyDrive/BhuDrishti"
else:  # Kaggle: attach the data as a dataset
    ROOT = "/kaggle/input/bhudrishti"

WORK = f"/content/mintpy_work/{REGION}_{TRACK}" if IN_COLAB else f"/kaggle/working/{REGION}_{TRACK}"
os.makedirs(WORK, exist_ok=True)
CFG = f"{ROOT}/mintpy_work/{REGION}_{TRACK}/{REGION}_{TRACK}.cfg"

# %% [markdown]
# The config contains absolute data paths from your laptop. Rewrite them to the Drive copy.

# %%
text = open(CFG, encoding="utf-8").read()
for line in text.splitlines():
    if line.startswith("mintpy.load.unwFile"):
        local_dir = line.split("=", 1)[1].strip().rsplit("/*/", 1)[0]
        text = text.replace(local_dir, f"{ROOT}/data/hyp3/{REGION}/{TRACK}")
        break
run_cfg = f"{WORK}/{REGION}_{TRACK}.cfg"
open(run_cfg, "w", encoding="utf-8").write(text)
print(text)

# %%
if "pyaps" in text and IN_COLAB:
    from google.colab import files

    print("Upload your .cdsapirc (Copernicus CDS API key file)")
    uploaded = files.upload()
    with open(os.path.expanduser("~/.cdsapirc"), "wb") as fh:
        fh.write(next(iter(uploaded.values())))
    os.chmod(os.path.expanduser("~/.cdsapirc"), 0o600)

# %%
subprocess.run(["smallbaselineApp.py", run_cfg, "--work-dir", WORK], check=True)

# %% [markdown]
# Copy the small outputs back to Drive, then run `bhudrishti compare` on your laptop.

# %%
keep = ["velocity.h5", "timeseries.h5", "temporalCoherence.h5", "maskTempCoh.h5"]
dest = f"{ROOT}/mintpy_work/{REGION}_{TRACK}"
os.makedirs(f"{dest}/inputs", exist_ok=True)
for name in keep:
    subprocess.run(["cp", f"{WORK}/{name}", dest], check=False)
subprocess.run(["cp", f"{WORK}/inputs/geometryGeo.h5", f"{dest}/inputs/"], check=False)
for name in os.listdir(WORK):
    if name.startswith("timeseries") and name.endswith(".h5"):
        subprocess.run(["cp", f"{WORK}/{name}", dest], check=False)
