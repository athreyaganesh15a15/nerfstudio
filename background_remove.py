import cv2
import numpy as np
import os
from pathlib import Path

# === CONFIGURATION ===
PREFIX_FILTER = "gen_gemini"  # Only process files starting with this
DEFAULT_TOLERANCE = 40        # Starting fuzziness for color matching
# =====================

current_image = None
original_image = None
display_image = None
mask = None
seed_color = None
tolerance = DEFAULT_TOLERANCE

def clean_mask(mask_bool, min_neighbors=5):
    """
    Smart cleanup: A pixel is background only if it has enough background neighbors.
    Prevents holes in the object.
    """
    mask_int = mask_bool.astype(np.uint8)
    # Count neighbors using convolution (much faster than loops)
    kernel = np.ones((3,3), np.uint8)
    kernel[1,1] = 0
    neighbor_count = cv2.filter2D(mask_int, -1, kernel)
    
    # Return True where original is True AND it has enough neighbors
    return (mask_bool & (neighbor_count >= min_neighbors))

def update_preview():
    global display_image, mask, current_image, seed_color, tolerance
    
    if seed_color is None:
        cv2.imshow("Editor", current_image)
        return

    # 1. Calculate Distance from Seed Color
    # Convert to float for accurate math
    img_float = current_image.astype(np.float32)
    diff = np.abs(img_float - seed_color) # Simple Manhattan distance for speed
    dist = np.sum(diff, axis=2)
    
    # 2. Create Mask based on Tolerance
    # Pixels closer than 'tolerance' are candidates for background
    raw_mask = dist < tolerance
    
    # 3. Smart Cleanup (Optional but recommended)
    final_mask = clean_mask(raw_mask)
    
    # 4. Create Preview
    # We create a checkerboard pattern to show transparency
    h, w, _ = current_image.shape
    checkerboard = np.zeros((h, w, 3), dtype=np.uint8)
    checkerboard[:] = (200, 200, 200) # Light grey
    # Draw simple grid
    checkerboard[::20, ::20] = (100, 100, 100) # Darker grey dots
    
    # Where mask is False (Foreground), use original image
    # Where mask is True (Background), use checkerboard
    # We need to broadcast the boolean mask to 3 channels
    mask_3ch = np.stack([final_mask]*3, axis=2)
    
    preview = np.where(mask_3ch, checkerboard, current_image)
    
    # Store the mask for saving later
    mask = final_mask
    
    cv2.imshow("Editor", preview)

def mouse_callback(event, x, y, flags, param):
    global seed_color
    if event == cv2.EVENT_LBUTTONDOWN:
        # Sample color at (y, x) because numpy is (row, col)
        seed_color = current_image[y, x]
        print(f"Sampled Color: {seed_color} at ({x}, {y})")
        update_preview()

def on_trackbar(val):
    global tolerance
    tolerance = val
    update_preview()

def save_result(path):
    global current_image, mask
    if mask is None: return False
    
    # Convert BGR (OpenCV) to RGBA (PIL/Standard)
    # OpenCV loads as BGR, we need to save as RGBA
    b, g, r = cv2.split(current_image)
    
    # Create Alpha channel: 0 where background, 255 where foreground
    # mask is True for Background -> 0
    alpha = np.where(mask, 0, 255).astype(np.uint8)
    
    # Merge
    rgba = cv2.merge([b, g, r, alpha])
    
    # Save (OpenCV uses BGR convention for the color channels, but PNG supports Alpha)
    # cv2.imwrite saves as BGRA if 4 channels are provided
    cv2.imwrite(str(path), rgba)
    return True

def main():
    global current_image, original_image, seed_color, tolerance, mask

    # 1. Get Folder
    user_input = input("Enter path to images folder: ").strip().replace('"', '').replace("'", "")
    folder = Path(user_input)
    
    if not folder.exists():
        print("Folder not found.")
        return

    # 2. Setup Window
    cv2.namedWindow("Editor")
    cv2.setMouseCallback("Editor", mouse_callback)
    cv2.createTrackbar("Tolerance", "Editor", DEFAULT_TOLERANCE, 150, on_trackbar)
    
    print("\n=== CONTROLS ===")
    print(" [ Click ] : Pick background color")
    print(" [ Slider] : Adjust selection strength")
    print(" [  S  ]   : SAVE and Go to Next")
    print(" [  N  ]   : Skip (No changes)")
    print(" [  R  ]   : Reset current image")
    print(" [  Q  ]   : Quit")
    print("================")

    # 3. Iterate Files
    files = sorted([f for f in folder.iterdir() if f.name.startswith(PREFIX_FILTER)])
    
    for i, file_path in enumerate(files):
        # Load Image
        # cv2.imread loads without Alpha by default (BGR)
        img = cv2.imread(str(file_path))
        if img is None: continue
        
        current_image = img.copy()
        original_image = img.copy()
        seed_color = None
        mask = None
        tolerance = DEFAULT_TOLERANCE
        cv2.setTrackbarPos("Tolerance", "Editor", DEFAULT_TOLERANCE)
        
        print(f"[{i+1}/{len(files)}] {file_path.name}")
        
        cv2.imshow("Editor", current_image)
        
        while True:
            key = cv2.waitKey(10) & 0xFF
            
            if key == ord('s'): # Save
                if mask is not None:
                    save_result(file_path) # Overwrite
                    print("  -> Saved.")
                else:
                    print("  -> Skipped (No background selected).")
                break
                
            elif key == ord('n'): # Next/Skip
                print("  -> Skipped.")
                break
                
            elif key == ord('r'): # Reset
                seed_color = None
                mask = None
                cv2.imshow("Editor", original_image)
                
            elif key == ord('q'): # Quit
                cv2.destroyAllWindows()
                return

    cv2.destroyAllWindows()
    print("Done!")

if __name__ == "__main__":
    main()