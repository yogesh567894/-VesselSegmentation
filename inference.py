import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
import SimpleITK
import torch
import monai
import numpy as np
from skimage import transform
from scipy.special import expit
import matplotlib.pyplot as plt


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = monai.networks.nets.UNet(
    spatial_dims=2,
    in_channels=3,
    out_channels=1,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2,
).to(device)

checkpoint_path = "./best_metric_model_segmentation2d_dict.pth"
if not os.path.exists(checkpoint_path):
    print(f"ERROR: Checkpoint not found at {checkpoint_path}")
    print(f"Current directory: {os.getcwd()}")
    print(f"Files in current dir: {os.listdir('.')}")
    import sys
    sys.exit(1)

print(f"Loading checkpoint from: {checkpoint_path}")
print(f"Checkpoint file size: {os.path.getsize(checkpoint_path) / 1024 / 1024:.1f} MB")

checkpoint = torch.load(checkpoint_path, map_location=device)
print(f"Checkpoint keys: {checkpoint.keys() if isinstance(checkpoint, dict) else 'Not a dict'}")

model.load_state_dict(checkpoint)
print("Model weights loaded successfully")

# Set to evaluation mode
model.eval()
print(f"Model device: {device}")
print("Model set to eval mode")

fig, ax = plt.subplots(1, 2, figsize=(7, 7), constrained_layout=True)

# Read the image
image_path = "VesselSegmentation/test/input/01_test.tif"
print(f"Loading image from: {image_path}")
print(f"Current working directory: {os.getcwd()}")

if not os.path.exists(image_path):
    print(f"ERROR: Image not found at {image_path}")
    import sys
    sys.exit(1)

image = SimpleITK.ReadImage(image_path)
image = SimpleITK.GetArrayFromImage(image)
image = np.array(image)
shape = image.shape
print(f"Loaded image shape: {shape}, dtype: {image.dtype}, min: {image.min()}, max: {image.max()}")

# Handle different image formats
if len(shape) == 3 and shape[0] == 3:
    # If channels are first (3, H, W), transpose to (H, W, 3)
    image = np.transpose(image, (1, 2, 0))
    shape = image.shape
    print(f"Transposed image shape: {shape}")

# Plot the image
print("Plotting input image...")
ax[0].imshow(image)
ax[0].axis("off")
ax[0].set_title("input")

# Pre-process the image
print("Pre-processing image...")
image_for_model = transform.resize(image, (512, 512), order=3)
image_for_model = image_for_model.astype(np.float32) / 255.
print(f"Normalized image - min: {image_for_model.min()}, max: {image_for_model.max()}, mean: {image_for_model.mean()}")

image_for_model = image_for_model.transpose((2, 0, 1))
print(f"After transpose - shape: {image_for_model.shape}")
print(f"Channel 0 stats - min: {image_for_model[0].min()}, max: {image_for_model[0].max()}, mean: {image_for_model[0].mean()}")

image_for_model = torch.from_numpy(image_for_model).to(device).reshape(1, 3, 512, 512)
print(f"Model input tensor shape: {image_for_model.shape}, dtype: {image_for_model.dtype}")
print(f"Model input tensor - min: {image_for_model.min()}, max: {image_for_model.max()}, mean: {image_for_model.mean()}")

# Do the forward pass
print("Running model inference...")
with torch.no_grad():
    out = model(image_for_model).squeeze().data.cpu().numpy()
print(f"Raw output shape: {out.shape}, dtype: {out.dtype}")
print(f"Raw output stats - min: {out.min()}, max: {out.max()}, mean: {out.mean()}, std: {out.std()}")
print(f"First 10 values: {out.flat[:10]}")

# Apply resize
print("\nResizing output...")
out_resized = transform.resize(out, shape[:-1], order=3) if len(shape) == 3 else transform.resize(out, shape, order=3)
print(f"After resize - min: {out_resized.min()}, max: {out_resized.max()}, mean: {out_resized.mean()}")

# Apply sigmoid 
print("\nApplying sigmoid...")
sigmoid_out = expit(out_resized)
print(f"After sigmoid - min: {sigmoid_out.min()}, max: {sigmoid_out.max()}, mean: {sigmoid_out.mean()}")
print(f"Values > 0.5: {(sigmoid_out > 0.5).sum()} / {sigmoid_out.size}")
print(f"Values > 0.3: {(sigmoid_out > 0.3).sum()} / {sigmoid_out.size}")
print(f"Values > 0.1: {(sigmoid_out > 0.1).sum()} / {sigmoid_out.size}")
print(f"First 10 sigmoid values: {sigmoid_out.flat[:10]}")

# Use lower threshold to debug
threshold = 0.35
out_binary = (sigmoid_out > threshold)
print(f"\nUsing threshold {threshold}")
print(f"Binary mask - True pixels: {out_binary.sum()}, Total pixels: {out_binary.size}, Percentage: {100*out_binary.sum()/out_binary.size:.1f}%")

out_display = (out_binary * 255).astype(np.uint8)
print(f"Final output shape: {out_display.shape}, min: {out_display.min()}, max: {out_display.max()}")

# Plot the prediction
print("Plotting prediction...")
ax[1].imshow(out_display, cmap="gray")
ax[1].axis("off")
ax[1].set_title("prediction")

print("Saving and displaying figure...")
plt.tight_layout()
plt.savefig("inference_result.png", dpi=150, bbox_inches='tight')
print("Saved to inference_result.png")
plt.show()
print("Done!")
